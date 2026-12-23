use anyhow::{anyhow, Result};
use std::collections::{HashMap, HashSet};

use super::config::Config;
use super::mir::{Instruction, Mir};
use super::serializer::MirWriter;
use super::symbol::Loc;

// #[derive(Debug)]
pub struct Compactor {
    config: Config,
    code: MirWriter,           // the revised mir
    live: HashMap<Loc, usize>, // the map of live Stack slots and their last used position
    stack: HashMap<Loc, Loc>,  // the map of old Stack slots to new Stack slots
    pool: Vec<Loc>,            // the pool of Stack slots available to reuse
    count_stack: u32,          // next stack id to use if the pool is empty
    in_loop: Vec<bool>,        // whether each instruction lies in a loop (`find_loops`)
    fixed: u32,
}

impl Compactor {
    pub fn new(config: Config) -> Compactor {
        let fixed = config.fixed();
        Compactor {
            config,
            code: MirWriter::new(),
            live: HashMap::new(),
            stack: HashMap::new(),
            pool: Vec::new(),
            count_stack: fixed,
            in_loop: Vec::new(),
            fixed,
        }
    }

    /// An error (and `mir` as it was) if the code reads a slot it never writes before: a
    /// corrupt saved file (`Mir::validate` does not follow the slots), or an optimization that
    /// dropped a `Save` still needed.
    pub fn compact(&mut self, mir: &mut Mir) -> Result<usize> {
        self.find_loops(mir);
        self.collect_last(mir); // first pass, collect live info
        self.compact_stack(mir)?; // second pass, rename stack slots
        mir.code = std::mem::take(&mut self.code);
        Ok((self.count_stack) as usize)
    }

    fn push(&mut self, ins: Instruction) {
        self.code.push(&ins);
    }

    /*
     * find_loops marks the instructions in a loop: from a label to a later jump back to it. A
     * slot freed at its last use inside a loop could be reused before the next iteration
     * reads it again. Forward jumps make no loop (with them only, an instruction runs after
     * every instruction before it that runs), whether or not a jump to the end of an if/else
     * exists (`simd_branch` drops it).
     */
    fn find_loops(&mut self, mir: &Mir) {
        let mut labels: HashMap<String, usize> = HashMap::new();
        let mut loops: Vec<(usize, usize)> = Vec::new(); // (label, jump back)
        let mut count = 0;

        for (ip, ins) in mir.code.iter().enumerate() {
            match ins {
                Instruction::Label { label } => {
                    labels.insert(label, ip);
                }
                Instruction::Branch { label } | Instruction::BranchIf { label, .. } => {
                    if let Some(&start) = labels.get(&label) {
                        loops.push((start, ip));
                    }
                }
                _ => {}
            }
            count = ip + 1;
        }

        // +1 where a loop starts, -1 after it ends
        let mut edges = vec![0i32; count + 1];

        for (start, end) in loops {
            edges[start] += 1;
            edges[end + 1] -= 1;
        }

        let mut depth = 0;

        self.in_loop = edges[..count]
            .iter()
            .map(|e| {
                depth += e;
                depth > 0
            })
            .collect();
    }

    fn collect_last(&mut self, mir: &Mir) {
        for (ip, ins) in mir.code.iter().enumerate() {
            match ins {
                Instruction::Load { loc, .. }
                | Instruction::IfElse { cond: loc, .. }
                | Instruction::LoadMath { loc, .. }
                | Instruction::LoadComplex { loc, .. } => {
                    if let Loc::Stack(idx) = loc
                        && idx >= self.fixed
                        && let Some(x) = self.live.get_mut(&loc)
                    {
                        *x = ip;
                    }
                }
                Instruction::LoadArgs { locs, .. } => {
                    for loc in locs {
                        if let Loc::Stack(idx) = loc
                            && idx >= self.fixed
                            && let Some(x) = self.live.get_mut(&loc)
                        {
                            *x = ip;
                        }
                    }
                }
                Instruction::Save { loc, .. } | Instruction::SaveComplex { loc, .. } => {
                    if let Loc::Stack(idx) = loc
                        && idx >= self.fixed
                    {
                        self.live.insert(loc, ip);
                    }
                }
                _ => {}
            }
        }
    }

    fn save(&mut self, loc: Loc) -> Loc {
        if let Loc::Stack(idx) = loc {
            if idx < self.fixed {
                loc
            } else if let Some(Loc::Stack(s)) = self.stack.get(&loc) {
                // A stack slot can be assigned more than once in loops (ϕ-constructs)
                Loc::Stack(*s)
            } else {
                let l = match self.pool.pop() {
                    Some(l) => l, // pool is not empty
                    None => {
                        let l = Loc::Stack(self.count_stack);
                        self.count_stack += if self.config.is_complex() { 2 } else { 1 };
                        l
                    }
                };
                self.stack.insert(loc, l);
                l
            }
        } else {
            loc
        }
    }

    /// the new slot of `loc` (a read at `ip`), returned to the pool after its last read: a
    /// slot last read by a call's `LoadArgs` is free after the call (its result is saved after
    /// it, and the funclet reads the arguments during the call)
    fn load(&mut self, loc: Loc, ip: usize) -> Result<Loc> {
        if let Loc::Stack(idx) = loc {
            if idx < self.fixed {
                Ok(loc)
            } else {
                let l = self
                    .stack
                    .get(&loc)
                    .ok_or_else(|| anyhow!("instruction {} reads {:?}, never written", ip, loc))?;
                let last = self.live.get(&loc).unwrap();

                // stack slots are not returned to the pool inside loops.
                // We can do better by delaying return to the branch at
                // the end of the loop, but this would add complexity.
                if *last == ip && !self.in_loop[ip] {
                    self.pool.push(*l);
                }
                Ok(*l)
            }
        } else {
            Ok(loc)
        }
    }

    fn compact_stack(&mut self, mir: &Mir) -> Result<()> {
        for (ip, ins) in mir.code.iter().enumerate() {
            match &ins {
                Instruction::Load { dst, loc } => {
                    let l = self.load(*loc, ip)?;
                    self.push(Instruction::Load { dst: *dst, loc: l });
                }
                Instruction::LoadComplex { xd, yd, loc } => {
                    let l = self.load(*loc, ip)?;
                    self.push(Instruction::LoadComplex {
                        xd: *xd,
                        yd: *yd,
                        loc: l,
                    });
                }
                Instruction::LoadArgs {
                    locs,
                    complex,
                    ultra,
                } => {
                    // an argument passed twice is freed once
                    let mut seen: HashSet<Loc> = HashSet::new();
                    let l = locs
                        .iter()
                        .map(|x| {
                            if seen.insert(*x) {
                                self.load(*x, ip)
                            } else {
                                Ok(*self.stack.get(x).unwrap_or(x))
                            }
                        })
                        .collect::<Result<Vec<Loc>>>()?;
                    self.push(Instruction::LoadArgs {
                        locs: l,
                        complex: *complex,
                        ultra: *ultra,
                    })
                }
                Instruction::LoadMath { op, dst, s1, loc } => {
                    let l = self.load(*loc, ip)?;
                    self.push(Instruction::LoadMath {
                        op: *op,
                        dst: *dst,
                        s1: *s1,
                        loc: l,
                    })
                }
                Instruction::IfElse {
                    dst,
                    true_val,
                    false_val,
                    cond,
                } => {
                    let l = self.load(*cond, ip)?;
                    self.push(Instruction::IfElse {
                        dst: *dst,
                        true_val: *true_val,
                        false_val: *false_val,
                        cond: l,
                    });
                }
                Instruction::Save { src, loc } => {
                    let l = self.save(*loc);
                    self.push(Instruction::Save { src: *src, loc: l });
                }
                Instruction::SaveComplex { xs, ys, loc } => {
                    let l = self.save(*loc);
                    self.push(Instruction::SaveComplex {
                        xs: *xs,
                        ys: *ys,
                        loc: l,
                    });
                }
                Instruction::SaveArgs {
                    num_args,
                    complex,
                    ultra,
                    first,
                } => self.push(Instruction::SaveArgs {
                    num_args: *num_args,
                    complex: *complex,
                    ultra: *ultra,
                    first: *first,
                }),
                Instruction::Label { label } => {
                    self.push(Instruction::Label {
                        label: label.clone(),
                    });
                }
                Instruction::Branch { label } => {
                    self.push(Instruction::Branch {
                        label: label.clone(),
                    });
                }
                Instruction::BranchIf {
                    cond,
                    label,
                    is_else,
                } => {
                    self.push(Instruction::BranchIf {
                        cond: *cond,
                        label: label.clone(),
                        is_else: *is_else,
                    });
                }
                _ => {
                    self.push(ins.clone());
                }
            }
        }

        Ok(())
    }
}
