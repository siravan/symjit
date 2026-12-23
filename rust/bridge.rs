use std::collections::{HashMap, HashSet};

use anyhow::Result;

use crate::config::SPILL_AREA;
use crate::mir::ArithOp;
use crate::utils::Reg::Gen;

use super::config::{Config, Generated};
use super::mir::{BinOp, Instruction, Mir};
use super::serializer::MirWriter;
use super::symbol::Loc;
use super::utils::Reg;

/************************* BridgeAllocator ***************************/

#[derive(Clone, Debug)]
struct Span {
    loc: Loc,
    start: usize,
    end: usize,
    count: usize,
    valid: bool,
    first_is_load: bool, // the earliest access reads the slot (written outside this code)
    read_only: bool,     // a Mem or Param location, never written here: loaded at its first access
    reg: Option<Reg>,
}

/// The registers a bridge pass may use: those of the kernels its MIR is for
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Pool {
    /// the MIR every kernel shares (and the one saved): `Config::count_scratch`, the same on every
    /// target
    Portable,
    /// the wide MIR (`Config::wants_wide_mir`): `Config::wide_scratch`, the registers of the
    /// AVX-512 kernel on x86-64, of every kernel on AArch64 and RISC-V
    Wide,
    /// the fast-complex scalar kernel's MIR (`Config::wants_fast_complex_mir`): complex MIR as it
    /// is, a complex value per register
    FastComplex,
}

// #[derive(Clone)]
pub struct BridgeAllocator {
    config: Config,
    pool: Pool, // whose registers: the kernels the MIR is for
    live: Vec<u32>,
    defs: Vec<u32>, // registers written by each instruction (live or not)
    fixed: u32,     // slots below are the ABI/argument area, read by callees
    spans: HashMap<Loc, Span>,
    available: u32,
    is_complexified: bool,
    loaded: HashSet<Loc>, // read-only locations already loaded into their register (rewrite)
    labels: Vec<usize>,   // the positions of the labels
}

impl BridgeAllocator {
    /// For the MIR every kernel shares (`Pool::Portable`), or a copy of it (`Builder::prepare_kernel_mirs`)
    /// that only some kernels compile (`Pool::Wide`, `Pool::FastComplex`).
    pub fn with_pool(config: Config, pool: Pool) -> BridgeAllocator {
        BridgeAllocator {
            config: config.clone(),
            pool,
            live: Vec::new(),
            defs: Vec::new(),
            fixed: config.fixed(),
            spans: HashMap::new(),
            available: 0,
            is_complexified: false,
            loaded: HashSet::new(),
            labels: Vec::new(),
        }
    }

    pub fn optimize(&mut self, mir: &mut Mir) -> Result<()> {
        let code: Vec<Instruction> = mir.code.iter().collect();

        if Self::has_loop(&code) {
            return Ok(());
        }

        self.available = self.registers(mir.code.is_complexified);

        let code = if self.config.compress() {
            self.run_compressed(code)
        } else {
            self.run(&code)
        };

        let mut l = MirWriter::new();
        for q in code.iter() {
            l.push(q);
        }
        mir.code = l;
        // the bytecode interpreter jumps by them, and the code moved (a loaded MIR has no
        // `optimize_mir` after this to recompute them)
        mir.populate_labels();
        Ok(())
    }

    /// The `Gen` registers (a bit mask) the pool's kernels may use in MIR that is (or is not)
    /// complexified; also used by the `dag` allocator (`crate::dag`).
    pub(crate) fn registers(&mut self, is_complexified: bool) -> u32 {
        self.is_complexified = is_complexified;
        // complexified MIR: Gen(r) of the real code is the pair (4 + 2r, 5 + 2r); Gen(0), Gen(1)
        // (Temp, Right, complex division) and Gen(2), Gen(3) (the complexifier's T0, T1) are scratch
        let (n, shift) = if self.is_complexified {
            (2 * self.count_scratch(), 4)
        } else {
            (self.count_scratch(), 0)
        };
        // and only registers the kernels' generators can encode
        let gens = self.addressable_gens();
        ((((1u64 << n) - 1) << shift) & ((1u64 << gens) - 1)) as u32
    }

    /// A compressed program: the main body, then the funclets, each ending with an unconditional
    /// branch (`@success` after the main body, `.ret` after a funclet) and entered only through its
    /// labels, so each is allocated on its own. All funclets use the same argument slots
    /// (`Config::location`): with one span per slot over the whole program, none got a register.
    /// In a funclet, the argument area is its own (`fixed` = `SPILL_AREA`); in the main body it is
    /// the callees' (kernel-convention calls, the funclets' stack arguments).
    fn run_compressed(&mut self, code: Vec<Instruction>) -> Vec<Instruction> {
        let mut out = Vec::new();
        let mut seg: Vec<Instruction> = Vec::new();
        let mut in_body = true;
        for q in code.into_iter() {
            let end = matches!(&q, Instruction::Branch { label } if label == ".ret" || label == "@success");
            seg.push(q);
            if end {
                out.extend(self.run_segment(&seg, in_body));
                seg.clear();
                in_body = false;
            }
        }
        if !seg.is_empty() {
            out.extend(self.run_segment(&seg, in_body));
        }
        out
    }

    fn run_segment(&mut self, code: &[Instruction], in_body: bool) -> Vec<Instruction> {
        self.live.clear();
        self.defs.clear();
        self.spans.clear();
        self.loaded.clear();
        self.labels.clear();
        self.fixed = if in_body {
            self.config.fixed()
        } else {
            SPILL_AREA as u32
        };
        self.run(code)
    }

    /// How a funclet's `SaveArgs` (its plain entry) is lowered: the arguments every kernel takes in
    /// registers (`Config::register_args`) come from `Reg::Raw(i)` into their slots
    /// (`Config::location`), as `Save`s or as moves into the slots' registers; the others are
    /// saved by a `SaveArgs` from the first not lowered (each kernel those it takes in registers).
    /// Also the `Gen` registers (a mask) that are one of those machine registers in some kernel
    /// compiled from this MIR: live at the entry, so that no slot gets one of them before its
    /// argument is read. None: not lowered (`SaveArgs` stays).
    fn lowering(&self, num_args: u8) -> Option<(Vec<(Reg, Loc)>, u32)> {
        // the shared MIR (compress mode has no wide or fast-complex copy), not yet complexified;
        // SSE kernels do not take arguments in registers
        if self.pool != Pool::Portable || self.is_complexified || self.config.is_sse() {
            return None;
        }
        let complex = self.config.is_complex();
        let n = num_args.min(self.config.register_args(complex));
        let moves = (0..n)
            .map(|i| (Reg::Raw(i), self.config.location(i)))
            .collect();
        let alias = (0..n).fold(0, |m, i| m | self.raw_alias(i));
        Some((moves, alias))
    }

    /// The `Gen` registers (a mask) that are `Reg::Raw(i)` in some kernel compiled from this MIR:
    /// live wherever argument i is still to be read, so that no move writes one of them before
    /// (in the lowered `SaveArgs`, and in its moves when a saved MIR is bridged again on load)
    fn raw_alias(&self, i: u8) -> u32 {
        (0..32u8)
            .filter(|&g| self.aliases(g, i))
            .fold(0, |m, g| m | (1 << g))
    }

    /// The machine register of `Gen(g)` in the real kernels (each generator's `ϕ`)
    fn real_machine_reg(&self, g: u8) -> Option<u8> {
        if self.config.is_amd64() {
            Some(g + 2) // amd/mod.rs
        } else if self.config.is_arm64() {
            crate::arm::FMAP.get(g as usize).copied()
        } else if self.config.is_riscv64() {
            crate::riscv64::FMAP.get(g as usize).copied()
        } else {
            None
        }
    }

    /// Whether `Gen(g)` of this MIR is the machine register of `Reg::Raw(i)` in some kernel compiled
    /// from it: a real (or complexified) program's kernels; a complex program's fast-complex
    /// kernel (argument i packed in register i) and its complexified kernels (complex `Gen(g)` is
    /// the pair `Gen(4 + 2g)`, `Gen(5 + 2g)`, argument i the pair 2i, 2i + 1)
    fn aliases(&self, g: u8, i: u8) -> bool {
        if !self.config.is_complex() || self.is_complexified {
            return self.real_machine_reg(g) == Some(i);
        }
        let fast = if self.config.is_amd64() {
            Some(g + 4) // amd/complex.rs
        } else if self.config.is_arm64() {
            crate::arm::FMAP.get(g as usize).copied()
        } else {
            None
        };
        let pair = [4 + 2 * g, 5 + 2 * g].map(|r| self.real_machine_reg(r));
        fast == Some(i)
            || pair
                .iter()
                .any(|r| *r == Some(2 * i) || *r == Some(2 * i + 1))
    }

    /// The allocation of straight-line `code`, its rewrite and coalescing.
    fn run(&mut self, code: &[Instruction]) -> Vec<Instruction> {
        self.find_live(code);
        self.allocate();
        let code = self.rewrite(code);
        let code = Self::peephole(code.iter().collect());
        crate::coalesce::coalesce(code.iter().collect(), self.is_complexified)
    }

    /// The registers of the pool (`Config::count_scratch` and its counterparts)
    fn count_scratch(&self) -> u32 {
        match self.pool {
            Pool::Portable => self.config.count_scratch() as u32,
            Pool::Wide => self.config.wide_scratch() as u32,
            Pool::FastComplex => self.config.addressable_gens(Generated::Scalar, true) as u32,
        }
    }

    /// The `Gen` registers the generators of the pool's kernels encode
    fn addressable_gens(&self) -> u32 {
        let direct = self.config.is_complex() && !self.is_complexified;
        (match self.pool {
            Pool::Portable => self.config.addressable_gens(Generated::Scalar, direct),
            // complex MIR: the wide kernels compile it complexified, never as it is
            Pool::Wide => {
                let kernel = if self.config.is_amd64() {
                    Generated::SimdF64x8
                } else {
                    Generated::Scalar
                };
                self.config.addressable_gens(kernel, false)
            }
            Pool::FastComplex => self.config.addressable_gens(Generated::Scalar, true),
        }) as u32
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

    /// A read of `loc` at `ip` (the code is walked backwards: the last access comes first).
    /// `cond`: read where it cannot be replaced by a register (`LoadArgs`).
    fn load(&mut self, loc: &Loc, ip: usize, cond: bool) {
        let (cond, read_only) = match loc {
            // the ABI/argument area is read by callees
            Loc::Stack(idx) => (cond || *idx < self.fixed, false),
            Loc::Mem(_) | Loc::Param(_) => (cond, true),
        };
        match self.spans.get_mut(loc) {
            Some(s) => {
                s.count += 1;
                s.valid &= !cond;
                s.start = ip;
                s.first_is_load = true;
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
                        first_is_load: true,
                        read_only,
                        reg: None,
                    },
                );
            }
        }
    }

    /// A write of `loc` at `ip`. A Mem or Param location that is written is not promoted: the
    /// write must reach memory (an output), and its reads may come before or after it.
    fn save(&mut self, loc: &Loc, ip: usize) {
        let keep = match loc {
            Loc::Stack(idx) => *idx >= self.fixed,
            Loc::Mem(_) | Loc::Param(_) => false,
        };
        match self.spans.get_mut(loc) {
            Some(s) => {
                s.start = ip;
                s.first_is_load = false;
                s.valid &= keep;
            }
            None => {
                self.spans.insert(
                    *loc,
                    Span {
                        loc: *loc,
                        start: ip,
                        end: ip,
                        count: 0,
                        valid: keep,
                        first_is_load: false,
                        read_only: false,
                        reg: None,
                    },
                );
            }
        }
    }

    /// The registers live before each instruction (`live`) and those each writes (`defs`), the
    /// spans of the memory locations, and the labels' positions. The code has no loops (see
    /// `optimize`): every jump goes forward, so walking backwards the liveness at its target is
    /// known when the jump is reached, and a register live at the target is live at the jump.
    /// (A register written in both branches of an if/else and read after them, as in MIR that
    /// went through this pass already, stays live in the then branch.)
    fn find_live(&mut self, code: &[Instruction]) {
        let mut u: u32 = 0;
        let mut at_label: HashMap<&str, u32> = HashMap::new();
        // a jump out of the code (a label it does not define): everything may be read there
        let available = self.available;
        let target = |at: &HashMap<&str, u32>, label: &str| -> u32 {
            at.get(label).copied().unwrap_or(available)
        };

        for (i, q) in code.iter().rev().enumerate() {
            let ip = code.len() - i - 1;
            self.defs.push(Self::written(q));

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
                    if let Reg::Raw(i) = src {
                        u |= self.raw_alias(*i);
                    }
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
                Instruction::LoadArgs { locs, .. } => {
                    // the arguments are read here, not through Load: keep them on the stack
                    for loc in locs {
                        self.load(loc, ip, true);
                    }
                }
                Instruction::SaveArgs {
                    num_args,
                    ultra: false,
                    first: 0,
                    ..
                } => {
                    // lowered (see `rewrite`): the slots are written here, from the argument
                    // registers, which are live here (a `Raw` read is no `Gen` read)
                    if let Some((moves, alias)) = self.lowering(*num_args) {
                        for (_, loc) in moves.iter() {
                            self.save(loc, ip);
                        }
                        u |= alias;
                    }
                }
                Instruction::SaveArgs { .. } => {}
                Instruction::Mov { dst, s1 } => {
                    u = Self::lhs(u, dst);
                    u = Self::rhs(u, s1);
                    if let Reg::Raw(i) = s1 {
                        u |= self.raw_alias(*i);
                    }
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
                    // a `Select` if the condition gets a register (`rewrite`)
                    self.load(cond, ip, false);
                }
                Instruction::Select {
                    dst,
                    cond,
                    true_val,
                    false_val,
                } => {
                    u = Self::lhs(u, dst);
                    u = Self::rhs(u, cond);
                    u = Self::rhs(u, true_val);
                    u = Self::rhs(u, false_val);
                }
                Instruction::Branch { label } => {
                    u = if label == ".ret" {
                        0
                    } else {
                        target(&at_label, label)
                    };
                }
                Instruction::BranchIf { cond, label, .. } => {
                    u |= target(&at_label, label);
                    u = Self::rhs(u, cond);
                }
                Instruction::Call { .. } => {
                    // all registers are clobbered in a call. Narrowing this for funclet calls
                    // (only compressed programs have them) to the
                    // registers a funclet writes would not pay: those are its body's and its
                    // argument registers (xmm0.. at the call: Gen(r) is xmm(r + 4) in fast
                    // complex, other layouts per generator), a median of 5-12 of the 12 fast
                    // complex Gens; 85-98% of the stack values read across a call cross more
                    // than 16 calls, and a register survives all of them for 9-57%: at most
                    // 1-2.5% of the executed MIR (Symbolica's 3-loop evaluator, GL297)
                    u = self.available;
                }
                Instruction::Label { label } => {
                    self.labels.push(ip);
                    at_label.insert(label, u);
                }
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
        self.defs.reverse();
        self.labels.reverse();
    }

    fn written(q: &Instruction) -> u32 {
        let mut d = 0;
        let mut w = |r: &Reg| {
            if let Gen(r) = r {
                d |= 1 << r;
            }
        };
        match q {
            Instruction::Bi { dst, .. }
            | Instruction::Uni { dst, .. }
            | Instruction::LoadConst { dst, .. }
            | Instruction::Load { dst, .. }
            | Instruction::Mov { dst, .. }
            | Instruction::Fused { dst, .. }
            | Instruction::Select { dst, .. }
            | Instruction::IfElse { dst, .. }
            | Instruction::LoadMath { dst, .. }
            | Instruction::LoadConstMath { dst, .. } => w(dst),
            Instruction::LoadComplex { xd, yd, .. } | Instruction::ComplexBi { xd, yd, .. } => {
                w(xd);
                w(yd)
            }
            _ => {}
        }
        d
    }

    /// A stack slot: written before it is read, and read. A read-only location: read at least
    /// `MIN_READS` times, and no label inside its span (a jump into the span would skip the load
    /// at its first access).
    fn eligible(&self, s: &Span) -> bool {
        // a long span rarely finds a free register, and walking it costs O(length): in the GL297
        // evaluators (up to 139k instructions) no span longer than 570 (x86) / 4507 (AArch64) got
        // one, and spans under 2048 are 99.8-100% of those that did, at 1-2% of the time
        if s.end - s.start >= Self::MAX_SPAN {
            return false;
        }
        if s.read_only {
            s.first_is_load
                && s.count >= Self::MIN_READS
                && !self.labels.iter().any(|&l| l > s.start && l <= s.end)
        } else {
            !s.first_is_load && s.count > 0
        }
    }

    const MIN_READS: usize = 2;

    const MAX_SPAN: usize = 2048;

    fn used(&self, s: &Span) -> u32 {
        let mut u = 0;
        for i in s.start..=s.end {
            u |= self.live[i];
        }
        // a register written inside the span is clobbered even if its value is never read
        for i in s.start..s.end {
            u |= self.defs[i];
        }
        u
    }

    fn allocate(&mut self) {
        let mut spans: Vec<Span> = self
            .spans
            .values()
            .filter(|s| s.valid && self.eligible(s))
            .cloned()
            .collect();
        // the busiest first: by the average distance between uses (length / uses, in 1/1024),
        // which removes 5-7% more memory accesses than shortest first (GL297, x86-64 and
        // AArch64); ties by position, so that the allocation does not depend on the HashMap's
        // (per-process random) iteration order
        spans.sort_by_key(|s| ((s.end - s.start) * 1024 / s.count.max(1), s.start, s.end));

        for s in spans {
            let u = self.used(&s);
            let free = !u & self.available;
            let free = if self.is_complexified {
                free & (free >> 1) & 0x5555_5555 // r even, r and r + 1 free
            } else {
                free
            };
            if free != 0 {
                let r = free.trailing_zeros();
                let t = self.spans.get_mut(&s.loc).unwrap();
                t.reg = Some(Reg::Gen(r as u8));

                let mask = (if self.is_complexified { 3 } else { 1 }) << r;

                for i in s.start..=s.end {
                    self.live[i] |= mask;
                }
            }
        }
    }

    /// Removes the moves the rewrite leaves redundant: `r := r`, and `d := s` when an earlier
    /// `d := s` still holds (neither register written since, no label, branch or call between).
    fn peephole(code: Vec<Instruction>) -> MirWriter {
        let mut l = MirWriter::new();
        let mut copies: Vec<(Reg, Reg)> = Vec::new();

        for q in code.iter() {
            match q {
                Instruction::Mov { dst, s1 } => {
                    if dst == s1 || copies.contains(&(*dst, *s1)) {
                        continue;
                    }
                    copies.retain(|(d, s)| d != dst && s != dst);
                    copies.push((*dst, *s1));
                }
                Instruction::Label { .. }
                | Instruction::Branch { .. }
                | Instruction::BranchIf { .. }
                | Instruction::Call { .. }
                | Instruction::LoadArgs { .. }
                | Instruction::SaveArgs { .. }
                | Instruction::End => copies.clear(),
                q => {
                    let w = Self::written(q);
                    copies.retain(|(d, s)| !Self::is_in(d, w) && !Self::is_in(s, w));
                }
            }
            l.push(q);
        }

        l
    }

    fn is_in(r: &Reg, mask: u32) -> bool {
        match r {
            Gen(r) => mask & (1 << r) != 0,
            _ => true, // a special register (%$, ...) may be written implicitly
        }
    }

    /// The register of `loc`, if it has one; a read-only location is loaded into it at its first
    /// access (`l` gets the load).
    fn alloc_reg(&mut self, loc: &Loc, l: &mut MirWriter) -> Option<Reg> {
        let s = self.spans.get(loc)?;
        let r = s.reg?;
        if s.read_only && self.loaded.insert(*loc) {
            l.push(&Instruction::Load { dst: r, loc: *loc });
        }
        Some(r)
    }

    fn alloc_complex_reg(&mut self, loc: &Loc, l: &mut MirWriter) -> Option<(Reg, Reg)> {
        let s = self.spans.get(loc)?;
        let (x, y) = match s.reg? {
            Reg::Gen(t) => (Reg::Gen(t), Reg::Gen(t + 1)),
            _ => unreachable!(),
        };
        if s.read_only && self.loaded.insert(*loc) {
            l.push(&Instruction::LoadComplex {
                xd: x,
                yd: y,
                loc: *loc,
            });
        }
        Some((x, y))
    }

    fn rewrite(&mut self, code: &[Instruction]) -> MirWriter {
        let mut l = MirWriter::new();

        for q in code.iter() {
            match q {
                Instruction::Load { dst, loc } => {
                    if let Some(s1) = self.alloc_reg(loc, &mut l) {
                        let p = Instruction::Mov { dst: *dst, s1 };
                        l.push(&p);
                    } else {
                        l.push(q);
                    }
                }
                Instruction::Save { src, loc } => {
                    if let Some(dst) = self.alloc_reg(loc, &mut l) {
                        let p = Instruction::Mov { dst, s1: *src };
                        l.push(&p);
                    } else {
                        l.push(q);
                    }
                }
                Instruction::LoadMath { op, dst, s1, loc } => {
                    if let Some(s2) = self.alloc_reg(loc, &mut l) {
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
                Instruction::IfElse {
                    dst,
                    true_val,
                    false_val,
                    cond,
                } => {
                    if let Some(cond) = self.alloc_reg(cond, &mut l) {
                        l.push(&Instruction::Select {
                            dst: *dst,
                            cond,
                            true_val: *true_val,
                            false_val: *false_val,
                        });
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
                Instruction::SaveArgs {
                    num_args,
                    complex,
                    ultra: false,
                    first: 0,
                } => match self.lowering(*num_args) {
                    // the arguments a kernel takes in registers beyond the lowered ones first,
                    // saved before the moves write registers. The lowered arguments' registers
                    // are live here (`find_live`), so no slot's register is one of them: the
                    // moves cannot overwrite an argument not yet read
                    Some((moves, _)) => {
                        let first = moves.len() as u8;
                        if *num_args > first {
                            l.push(&Instruction::SaveArgs {
                                num_args: *num_args,
                                complex: *complex,
                                ultra: false,
                                first,
                            });
                        }
                        for (src, loc) in moves {
                            if let Some(dst) = self.alloc_reg(&loc, &mut l) {
                                l.push(&Instruction::Mov { dst, s1: src });
                            } else {
                                l.push(&Instruction::Save { src, loc });
                            }
                        }
                    }
                    None => l.push(q),
                },
                q => l.push(q),
            }
        }

        l
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A register written in both branches of an if/else and read after them (a join slot that an
    /// earlier pass gave a register, e.g. a saved `promote` MIR loaded again) is live in the then
    /// branch after its write there: the else branch's write does not end it on that path. A
    /// stack slot spanning the then branch's tail must not get it.
    #[test]
    fn join_register_live_across_else() {
        let config = Config::builtin();
        let mut a = BridgeAllocator::with_pool(config.clone(), Pool::Portable);
        a.available = a.registers(false);
        assert!(a.available & 0x7f == 0x7f);

        let s = Loc::Stack(config.fixed() + 3);
        let mut code: Vec<Instruction> = (0..5)
            .map(|r| Instruction::Load {
                dst: Gen(r),
                loc: Loc::Mem(r as u32),
            })
            .collect();
        code.extend([
            Instruction::BranchIf {
                cond: Gen(0),
                label: "else".into(),
                is_else: true,
            },
            // the then branch: the join register, then a stack slot written and read
            Instruction::Mov {
                dst: Gen(5),
                s1: Gen(1),
            },
            Instruction::Save {
                src: Gen(2),
                loc: s,
            },
            Instruction::LoadMath {
                op: ArithOp::Plus,
                dst: Gen(3),
                s1: Gen(3),
                loc: s,
            },
            Instruction::Branch {
                label: "end".into(),
            },
            Instruction::Label {
                label: "else".into(),
            },
            Instruction::Mov {
                dst: Gen(5),
                s1: Gen(2),
            },
            Instruction::Label {
                label: "end".into(),
            },
        ]);
        // every register read after the join
        for r in 0..6 {
            code.push(Instruction::Save {
                src: Gen(r),
                loc: Loc::Mem(10 + r as u32),
            });
        }
        code.push(Instruction::End);

        a.find_live(&code);
        // live before the stack slot's write and read (positions 7, 8): Gen(0..5)
        for ip in [7, 8] {
            assert_eq!(a.live[ip] & 0x3f, 0x3f, "live at {ip}: {:#x}", a.live[ip]);
        }
        a.allocate();
        let reg = a.spans[&s].reg;
        assert!(reg.is_some() && reg != Some(Gen(5)), "{reg:?}");
    }
}
