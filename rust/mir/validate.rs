//! Checks of a loaded MIR (a saved application, `.sjb` or JSON) before it is compiled: the code
//! generators trust the MIR they replay (`Mir::rerun`), and a corrupt or hand-made file could
//! make them panic (an undefined label, a static register), abort (a huge count), or write
//! outside the model memory, the stack or the parameters.
use anyhow::{anyhow, Result};

use super::super::config::{Config, SLICE_CAP};
use super::super::model::Program;
use super::super::symbol::Loc;
use super::super::utils::Reg;
use super::{Instruction, Mir};

/// A count of a loaded program (parameters, stack slots, loops) more than this above what its MIR
/// uses is refused: allocating it would abort the process.
pub const MAX_UNUSED_SLOTS: usize = 1 << 20;

/// The same for the states and outputs, whose copies the generators emit one by one: on ARM64 a
/// million of them put the prologue's and epilogue's conditional branches out of their range
/// (±1 MB).
pub const MAX_UNUSED_MEM: usize = 1 << 14;

/// The largest `stack_limit` of a loaded configuration: it sizes the stacks of the coroutines
/// (16 bytes per unit: 256 MB; the default is 1 << 20).
pub const MAX_STACK_LIMIT: usize = 1 << 24;

impl Config {
    /// Checks the limits of a loaded configuration (`.sjb` or JSON): the argument count and the
    /// stack limit, which size loops and allocations.
    pub fn check_loaded(&self) -> Result<()> {
        if self.num_args() as usize > SLICE_CAP {
            return Err(anyhow!(
                "num_args = {}: at most {}",
                self.num_args(),
                SLICE_CAP
            ));
        }
        if self.stack_limit() > MAX_STACK_LIMIT {
            return Err(anyhow!(
                "stack_limit = {}: at most {}",
                self.stack_limit(),
                MAX_STACK_LIMIT
            ));
        }
        Ok(())
    }
}

/// the labels the generators define themselves (`set_label("@...")`)
const GENERATOR_LABELS: [&str; 15] = [
    "@body",
    "@body_end",
    "@complex_root",
    "@consts",
    "@data",
    "@done",
    "@epi",
    "@epilogue",
    "@jump_over_complex_root",
    "@load",
    "@main",
    "@pro",
    "@save",
    "@self",
    "@success",
];

/// the sizes a loaded MIR is checked against
struct Bounds {
    mem: usize,
    stack: usize,
    params: usize,
    consts: usize,
    gens: u8,
    pair: usize,
    // `Reg::Raw`: this target's register arguments (`Config::register_args`), so that a MIR
    // lowered for a target passing more (AArch64's, loaded on x86-64) is refused
    raws: u8,
}

impl Mir {
    /// Checks a loaded MIR against its program: every register is one the generators have, every
    /// location is inside the model memory, the stack or the parameters (a complex number's two
    /// parts), every constant exists, every jump and subroutine call has its label, every other
    /// call a function (`find_op`), and the counts are not absurd (`MAX_UNUSED_SLOTS`,
    /// `MAX_UNUSED_MEM`).
    pub fn validate(&self, prog: &Program) -> Result<()> {
        let config = prog.config();
        config.check_loaded()?;

        let mem = prog.count_states + prog.count_obs + prog.count_diffs;
        let bounds = Bounds {
            mem,
            stack: prog.builder.stack_size().max(config.fixed() as usize),
            params: prog.count_params,
            consts: self.consts.len(),
            // the registers some generator can address (not what symjit's allocator uses: hand-made
            // MIR, e.g. pacrunner's AVX-512 kernels, uses xmm16-31); each generator checks its own
            // (`Mir::check_gens`)
            gens: config.loadable_gens(config.is_complex() && !self.code.is_complexified),
            pair: if config.is_complex() { 2 } else { 1 },
            raws: match (config.is_complex(), self.code.is_complexified) {
                (false, _) => config.register_args(false),
                (true, false) => config.register_args(true),
                (true, true) => 2 * config.register_args(true),
            },
        };

        // labels are defined once, and not with a name the generators use for their own
        // (`GENERATOR_LABELS`, the constant pool's)
        let mut defined: std::collections::HashSet<String> = std::collections::HashSet::new();
        for ins in self.code.iter() {
            if let Instruction::Label { label } = ins {
                // the constant pool's labels (`_const_0_`, `_func_sin_`, `_minus_zero_`, ...); MIR
                // labels are `.L<n>`, `.S<n>`, subroutines (topologies, `@<name>`)
                let pool = label.len() > 1 && label.starts_with('_') && label.ends_with('_');
                // the generators for complex MIR (fast complex) define the `@complex_root` funclet
                // themselves; complexified MIR (`Complexifier`), or a real program made from it,
                // defines it for the real generators, which do not
                let own = !(config.is_complex() && !self.code.is_complexified)
                    && (label == "@complex_root" || label == "@jump_over_complex_root");
                if !own && (pool || GENERATOR_LABELS.contains(&label.as_str())) {
                    return Err(anyhow!("label {} is reserved", label));
                }
                if !defined.insert(label.clone()) {
                    return Err(anyhow!("label {} is defined twice", label));
                }
            }
        }

        // the functions of the program's table (`Builder::ft`), whose addresses the generators
        // place after the code
        for name in prog.builder.ft.iter() {
            self.find_op(name)
                .map_err(|_| anyhow!("function {} is not defined", name))?;
        }

        // the largest index used of each region, to check the counts against
        let mut used = [0usize; 3];

        for (ip, ins) in self.code.iter().enumerate() {
            self.check(&ins, &bounds, &mut used)
                .map_err(|e| anyhow!("MIR instruction {} ({:?}): {}", ip, ins, e))?;
        }

        for (name, count, used, limit) in [
            (
                "states + outputs + differentials",
                mem,
                used[0],
                MAX_UNUSED_MEM,
            ),
            (
                "stack",
                prog.builder.stack_size(),
                used[1],
                MAX_UNUSED_SLOTS,
            ),
            ("parameters", prog.count_params, used[2], MAX_UNUSED_SLOTS),
            ("loops", prog.count_loops, 0, MAX_UNUSED_SLOTS),
        ] {
            if count > used.saturating_add(limit) {
                return Err(anyhow!(
                    "the program has {} {} (at most {} beyond those its code uses)",
                    count,
                    name,
                    limit
                ));
            }
        }

        Ok(())
    }

    fn check(&self, ins: &Instruction, b: &Bounds, used: &mut [usize; 3]) -> Result<()> {
        let reg = |r: &Reg| -> Result<()> {
            match r {
                Reg::Gen(n) if *n >= b.gens => Err(anyhow!(
                    "register Gen({}): the generators have {}",
                    n,
                    b.gens
                )),
                Reg::Static(_) => Err(anyhow!("a static register")),
                Reg::Raw(n) if *n >= b.raws => Err(anyhow!(
                    "register Raw({n}): this target passes {} arguments in registers",
                    b.raws
                )),
                _ => Ok(()),
            }
        };

        // a location read (`write` false) or written; `width` values from it
        let mut loc = |l: &Loc, write: bool, width: usize| -> Result<()> {
            let (idx, size, k) = match l {
                Loc::Mem(i) => (*i as usize, b.mem, 0),
                Loc::Stack(i) => (*i as usize, b.stack, 1),
                Loc::Param(_) if write => return Err(anyhow!("a parameter is written")),
                Loc::Param(i) => (*i as usize, b.params, 2),
            };
            if idx + width > size {
                return Err(anyhow!("{:?} is outside its region ({} values)", l, size));
            }
            used[k] = used[k].max(idx + width);
            Ok(())
        };

        let konst = |idx: &u32| -> Result<()> {
            if *idx as usize >= b.consts {
                Err(anyhow!("constant {} of {}", idx, b.consts))
            } else {
                Ok(())
            }
        };

        let label = |l: &String| -> Result<()> {
            // `.ret` returns from a subroutine; every generator defines `@success` (the exit
            // of compressed programs, `topology.rs`)
            if l == ".ret" || l == "@success" || self.labels.contains_key(l) {
                Ok(())
            } else {
                Err(anyhow!("label {} is not defined", l))
            }
        };

        match ins {
            Instruction::Nop | Instruction::End | Instruction::Label { .. } => {}
            Instruction::Uni { dst, s1, .. } | Instruction::Mov { dst, s1 } => {
                reg(dst)?;
                reg(s1)?;
            }
            Instruction::Bi { dst, s1, s2, .. } => {
                reg(dst)?;
                reg(s1)?;
                reg(s2)?;
            }
            Instruction::Fused {
                dst, a, b: x, c, ..
            } => {
                for r in [dst, a, x, c] {
                    reg(r)?;
                }
            }
            Instruction::Load { dst, loc: l } => {
                reg(dst)?;
                loc(l, false, b.pair)?;
            }
            Instruction::Save { src, loc: l } => {
                reg(src)?;
                loc(l, true, b.pair)?;
            }
            Instruction::LoadComplex { xd, yd, loc: l } => {
                reg(xd)?;
                reg(yd)?;
                loc(l, false, 2)?;
            }
            Instruction::SaveComplex { xs, ys, loc: l } => {
                reg(xs)?;
                reg(ys)?;
                loc(l, true, 2)?;
            }
            Instruction::LoadConst { dst, idx } => {
                reg(dst)?;
                konst(idx)?;
            }
            Instruction::LoadConstMath { dst, s1, idx, .. } => {
                reg(dst)?;
                reg(s1)?;
                konst(idx)?;
            }
            Instruction::LoadMath {
                dst, s1, loc: l, ..
            } => {
                reg(dst)?;
                reg(s1)?;
                loc(l, false, b.pair)?;
            }
            Instruction::LoadArgs { locs, .. } => {
                if locs.len() > SLICE_CAP {
                    return Err(anyhow!("{} arguments: at most {}", locs.len(), SLICE_CAP));
                }
                for l in locs {
                    loc(l, false, b.pair)?;
                }
            }
            Instruction::SaveArgs {
                num_args, first, ..
            } => {
                if *num_args as usize > SLICE_CAP {
                    return Err(anyhow!("{} arguments", num_args));
                }
                if *first > *num_args || *first > b.raws {
                    return Err(anyhow!("arguments saved from {} of {}", first, num_args));
                }
            }
            Instruction::IfElse {
                dst,
                true_val,
                false_val,
                cond,
            } => {
                for r in [dst, true_val, false_val] {
                    reg(r)?;
                }
                if !matches!(cond, Loc::Stack(_)) {
                    return Err(anyhow!("the condition is not on the stack"));
                }
                loc(cond, false, 1)?;
            }
            Instruction::Branch { label: l } => label(l)?,
            Instruction::BranchIf { cond, label: l, .. } => {
                reg(cond)?;
                label(l)?;
            }
            Instruction::Call { label: l, num_args } => {
                if *num_args > SLICE_CAP {
                    return Err(anyhow!("{} arguments: at most {}", num_args, SLICE_CAP));
                }
                // without arguments: a subroutine of the program (compressed programs, `rerun`
                // calls it as a funclet); with them, a function
                if *num_args == 0 {
                    if !self.labels.contains_key(l) {
                        return Err(anyhow!("subroutine {} is not defined", l));
                    }
                } else {
                    self.find_op(l)
                        .map_err(|_| anyhow!("function {} is not defined", l))?;
                }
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
                for r in [xd, yd, x1, y1, x2, y2] {
                    reg(r)?;
                }
            }
        }

        Ok(())
    }
}
