use std::collections::{HashMap, HashSet};

use anyhow::Result;

use crate::mir::ArithOp;
use crate::utils::Reg::Gen;

use super::config::Config;
use super::mir::{BinOp, Instruction, Mir};
use super::serializer::MirWriter;
use super::symbol::Loc;
use super::utils::Reg;

/************************* GreedyAllocator ***************************/

#[derive(Clone, Debug)]
struct Span {
    loc: Loc,
    start: usize,
    end: usize,
    count: usize,
    valid: bool,
    reg: Option<Reg>,
}

// #[derive(Clone)]
pub struct BridgeAllocator {
    config: Config,
    live: Vec<u32>,
    spans: HashMap<Loc, Span>,
    available: u32,
    is_complexified: bool,
    loaded: HashSet<Loc>,
}

impl BridgeAllocator {
    pub fn new(config: Config) -> BridgeAllocator {
        BridgeAllocator {
            config,
            live: Vec::new(),
            spans: HashMap::new(),
            available: 0,
            is_complexified: false,
            loaded: HashSet::new(),
        }
    }

    pub fn optimize(&mut self, mir: &mut Mir) -> Result<()> {
        if self.config.compress() {
            return Ok(());
        }

        let code: Vec<Instruction> = mir.code.iter().collect();

        if Self::has_loop(&code) {
            return Ok(());
        }

        self.is_complexified = mir.code.is_complexified;
        let n = self.config.count_scratch() * if self.is_complexified { 2 } else { 1 };
        self.available = (1 << n) - 1;

        self.find_live(&code);
        self.allocate();

        self.live.clear();

        // println!("{:?}", &self.spans);

        mir.code = std::mem::take(&mut self.rewrite(&code));
        Ok(())
    }

    fn has_loop(code: &[Instruction]) -> bool {
        let mut labels: HashSet<String> = HashSet::new();

        for q in code.iter() {
            match q {
                Instruction::Label { label } => {
                    labels.insert(label.clone());
                }
                Instruction::Branch { label } | Instruction::BranchIf { label, .. }
                    if labels.contains(label) =>
                {
                    return true;
                }
                _ => {}
            }
        }
        false
    }

    fn lhs(old: u32, r: &Reg) -> u32 {
        if let Gen(r) = r {
            old & !(1 << r)
        } else {
            old
        }
    }

    fn rhs(old: u32, r: &Reg) -> u32 {
        if let Gen(r) = r {
            old | (1 << r)
        } else {
            old
        }
    }

    fn load(&mut self, loc: &Loc, ip: usize, cond: bool) {
        // if let Loc::Stack(_) = &loc {
        match self.spans.get_mut(loc) {
            Some(s) => {
                s.count += 1;
                s.valid &= !cond;
                s.start = ip;
            }
            None => {
                self.spans.insert(
                    *loc,
                    Span {
                        loc: *loc,
                        start: ip,
                        end: ip,
                        count: 1,
                        valid: !cond,
                        reg: None,
                    },
                );
            }
        }
        //}
    }

    fn save(&mut self, loc: &Loc, ip: usize) {
        //if let Loc::Stack(_) = loc {
        match self.spans.get_mut(loc) {
            Some(s) => {
                s.start = ip;
            }
            None => {
                self.spans.insert(
                    *loc,
                    Span {
                        loc: *loc,
                        start: ip,
                        end: ip,
                        count: 0,
                        valid: matches!(loc, Loc::Stack(_)),
                        reg: None,
                    },
                );
                self.loaded.insert(*loc);
            }
        }
        //}
    }

    fn find_live(&mut self, code: &[Instruction]) {
        let mut u: u32 = 0;

        for (i, q) in code.iter().rev().enumerate() {
            let ip = code.len() - i - 1;

            match q {
                Instruction::Nop | Instruction::End => {}
                Instruction::Bi { dst, s1, s2, .. } => {
                    u = Self::lhs(u, dst);
                    u = Self::rhs(u, s1);
                    u = Self::rhs(u, s2);
                }
                Instruction::Uni { dst, s1, .. } => {
                    u = Self::lhs(u, dst);
                    u = Self::rhs(u, s1);
                }
                Instruction::LoadConst { dst, .. } => {
                    u = Self::lhs(u, dst);
                }
                Instruction::Load { dst, loc } => {
                    u = Self::lhs(u, dst);
                    self.load(loc, ip, false);
                }
                Instruction::Save { src, loc } => {
                    u = Self::rhs(u, src);
                    self.save(loc, ip);
                }
                Instruction::LoadComplex { xd, yd, loc } => {
                    u = Self::lhs(u, xd);
                    u = Self::lhs(u, yd);
                    self.load(loc, ip, false);
                }
                Instruction::SaveComplex { xs, ys, loc } => {
                    u = Self::rhs(u, xs);
                    u = Self::rhs(u, ys);
                    self.save(loc, ip);
                }
                Instruction::LoadArgs { .. } => {}
                Instruction::SaveArgs { .. } => {}
                Instruction::Mov { dst, s1 } => {
                    u = Self::lhs(u, dst);
                    u = Self::rhs(u, s1);
                }
                Instruction::Fused { dst, a, b, c, .. } => {
                    u = Self::lhs(u, dst);
                    u = Self::rhs(u, a);
                    u = Self::rhs(u, b);
                    u = Self::rhs(u, c);
                }
                Instruction::IfElse {
                    dst,
                    true_val,
                    false_val,
                    cond,
                } => {
                    u = Self::lhs(u, dst);
                    u = Self::rhs(u, true_val);
                    u = Self::rhs(u, false_val);
                    self.load(cond, ip, true);
                }
                Instruction::Branch { .. } => {}
                Instruction::BranchIf { .. } => {}
                Instruction::Call { .. } => {
                    u = self.available;
                }
                Instruction::Label { .. } => {}
                Instruction::LoadMath { dst, s1, loc, .. } => {
                    u = Self::lhs(u, dst);
                    u = Self::rhs(u, s1);
                    self.load(loc, ip, false);
                }
                Instruction::LoadConstMath { dst, s1, .. } => {
                    u = Self::lhs(u, dst);
                    u = Self::rhs(u, s1);
                }
                Instruction::ComplexBi {
                    xd,
                    yd,
                    x1,
                    y1,
                    x2,
                    y2,
                    ..
                } => {
                    u = Self::lhs(u, xd);
                    u = Self::lhs(u, yd);
                    u = Self::rhs(u, x1);
                    u = Self::rhs(u, y1);
                    u = Self::rhs(u, x2);
                    u = Self::rhs(u, y2);
                }
            }
            self.live.push(u);
        }

        self.live.reverse();
    }

    fn used(&self, s: &Span) -> u32 {
        let mut u = 0;
        for i in s.start..=s.end {
            u |= self.live[i];
        }
        u
    }

    fn allocate(&mut self) {
        let mut spans: Vec<Span> = self.spans.values().filter(|s| s.valid).cloned().collect();
        spans.sort_by_key(|a| a.end - a.start);

        for s in spans {
            let u = self.used(&s);
            if (!u & self.available).count_ones() >= if self.is_complexified { 2 } else { 1 } {
                let r = (!u & self.available).trailing_zeros();
                let t = self.spans.get_mut(&s.loc).unwrap();
                t.reg = Some(Reg::Gen(r as u8));

                let mask = (if self.is_complexified { 3 } else { 1 }) << r;

                for i in s.start..=s.end {
                    self.live[i] |= mask;
                }
            }
        }
    }

    fn alloc_reg(&mut self, loc: &Loc, l: &mut MirWriter) -> Option<Reg> {
        if !self.spans.contains_key(loc) {
            return None;
        }

        let s = self.spans.get(loc).unwrap();
        let r = s.reg?;

        if !self.loaded.contains(loc) {
            match loc {
                Loc::Mem(_) => l.push(&Instruction::Load { dst: r, loc: *loc }),
                Loc::Param(_) => l.push(&Instruction::Load { dst: r, loc: *loc }),
                _ => {}
            };
            self.loaded.insert(*loc);
        }

        Some(r)
    }

    fn alloc_complex_reg(&mut self, loc: &Loc, l: &mut MirWriter) -> Option<(Reg, Reg)> {
        if !self.spans.contains_key(loc) {
            return None;
        }

        let s = self.spans.get(loc).unwrap();
        let x = s.reg?;
        let y = match x {
            Reg::Gen(r) => Reg::Gen(r + 1),
            _ => unreachable!(),
        };

        if !self.loaded.contains(loc) {
            match loc {
                Loc::Mem(_) => l.push(&Instruction::LoadComplex {
                    xd: x,
                    yd: y,
                    loc: *loc,
                }),
                Loc::Param(_) => l.push(&Instruction::LoadComplex {
                    xd: x,
                    yd: y,
                    loc: *loc,
                }),
                _ => {}
            };
            self.loaded.insert(*loc);
        }

        Some((x, y))
    }

    fn rewrite(&mut self, code: &[Instruction]) -> MirWriter {
        let mut l = MirWriter::new();

        for q in code.iter() {
            match q {
                Instruction::Load { dst, loc } => {
                    if let Some(s1) = self.alloc_reg(&loc, &mut l) {
                        let p = Instruction::Mov { dst: *dst, s1 };
                        l.push(&p);
                    } else {
                        l.push(&q);
                    }
                }
                Instruction::Save { src, loc } => {
                    if let Some(dst) = self.alloc_reg(&loc, &mut l) {
                        let p = Instruction::Mov { dst, s1: *src };
                        l.push(&p);
                    } else {
                        l.push(q);
                    }
                }
                Instruction::LoadMath { op, dst, s1, loc } => {
                    if let Some(s2) = self.alloc_reg(&loc, &mut l) {
                        let op = match op {
                            ArithOp::Plus => BinOp::Plus,
                            ArithOp::Minus => BinOp::Minus,
                            ArithOp::Times => BinOp::Times,
                            ArithOp::Divide => BinOp::Divide,
                        };

                        let p = Instruction::Bi {
                            op,
                            dst: *dst,
                            s1: *s1,
                            s2,
                        };
                        l.push(&p);
                        // println!("{:?} <- {:?}", &p, &q);
                    } else {
                        l.push(q);
                    }
                }
                Instruction::LoadComplex { xd, yd, loc } => {
                    if let Some((x, y)) = self.alloc_complex_reg(loc, &mut l) {
                        l.push(&Instruction::Mov { dst: *xd, s1: x });
                        l.push(&Instruction::Mov { dst: *yd, s1: y });
                    } else {
                        l.push(q);
                    }
                }
                Instruction::SaveComplex { xs, ys, loc } => {
                    if let Some((x, y)) = self.alloc_complex_reg(loc, &mut l) {
                        l.push(&Instruction::Mov { dst: x, s1: *xs });
                        l.push(&Instruction::Mov { dst: y, s1: *ys });
                    } else {
                        l.push(q);
                    }
                }
                q => l.push(q),
            }
        }

        l
    }
}
