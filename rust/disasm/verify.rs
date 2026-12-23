//! A register verifier for compiled kernels (`Application::verify`): a data-flow check of the
//! machine code between `@body` and `@body_end`, on the disassembler's decoding. It finds the bugs
//! that are hardest to find otherwise: an instruction that reads a register or a memory slot that
//! holds no value (a scratch register clobbered by a generator method, a missing load), and the
//! outputs a kernel does not write.
//!
//! The analysis is a classic one, not a proof:
//!
//! * **Valid places** (forward, intersection at joins): at `@body` the FP/vector registers, the
//!   tracked general registers, the `Stack` slots and the outputs hold nothing; the inputs (the
//!   states, `Mem[0..count_states)`), the parameters and the constants are always valid. A read of a
//!   place that is not valid on every path to it is an **error**; at `@body_end` every output must be
//!   valid. Calls clobber the caller-saved registers of the platform and define the result
//!   registers.
//! * **Dead stores** (backward liveness, union at joins): a register or `Stack` slot written and
//!   then overwritten (or abandoned) before any read is a **warning** (dead code that was not
//!   removed, or a value that went to the wrong place).
//!
//! Memory is tracked in 8-byte granules (a `vmovupd ymm` store makes four valid). Registers are
//! tracked whole: an instruction that keeps part of its destination (`vmovsd xmm, xmm, xmm`, a lane
//! insert) counts as a write, and its merge source is not required to be valid. Funclets
//! (`call @complex_root`) are summarized: what they read before writing must be valid at each call,
//! and what they write on every path is valid after it.
//!
//! The rules of each instruction come from its text as the decoders write it (one spelling per
//! instruction); an instruction without a rule is reported as an error, so that a generator that
//! starts to emit a new instruction gets a rule here too.

use super::{decoder, plain, Item, Piece};
use crate::config::SPILL_AREA;
use anyhow::{anyhow, Result};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt;
use std::ops::Range;

/// how a called function takes its arguments
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Conv {
    /// in the first FP registers (`xmm0`, `xmm1` / `d0`, `d1` / `fa0`, `fa1`): this many
    Regs(usize),
    /// in the `__Arg` stack slots (`Stack[16..]`: external functions, kernel-convention calls;
    /// two per argument in complex programs):
    /// this many; the result in `Stack[4]`
    Stack(usize),
    /// a complex function with this many arguments: the first in the first two FP registers (its
    /// real and imaginary parts), the second in the stack slots whose address the first
    /// integer argument register holds, where the result is written
    Complex(usize),
}

/// What the verifier needs to know of the kernel besides its code.
#[derive(Clone, Debug)]
pub struct Frame {
    /// the bytes of one `Mem`/`Stack` slot: 8 × the kernel's lanes
    pub slot_bytes: usize,
    /// the `Mem` slots valid at `@body` (the inputs)
    pub inputs: Range<usize>,
    /// the `Mem` slots that must be valid at `@body_end` (the outputs)
    pub outputs: Range<usize>,
    /// the functions the kernel calls (as named in `_func_<op>_`) and how they take arguments
    pub calls: HashMap<String, Conv>,
}

/// constant tracking: a place that holds no known constant
const NOT_CONST: u32 = u32::MAX;

/// one finding
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Finding {
    pub pc: usize,
    pub insn: String,
    pub error: bool,
    pub message: String,
}

/// the findings of `verify` on one kernel
#[derive(Clone, Debug)]
pub struct Report {
    pub arch: String,
    pub kernel: String,
    /// the instructions analyzed (body and funclets)
    pub instructions: usize,
    pub findings: Vec<Finding>,
    /// constant tracking: the instructions of the body that compute a constant from constants
    /// (pool loads, immediates, zeroing idioms; parameters are not constants), and the math
    /// functions called with constant arguments: what constant folding would remove. Notes,
    /// neither errors nor warnings
    pub constants: Vec<Finding>,
    /// whether the clobber check ran: the kernel has `verify`'s trace labels (`@mir:..`)
    pub clobber_check: bool,
}

impl Report {
    pub fn errors(&self) -> impl Iterator<Item = &Finding> {
        self.findings.iter().filter(|f| f.error)
    }

    pub fn warnings(&self) -> impl Iterator<Item = &Finding> {
        self.findings.iter().filter(|f| !f.error)
    }

    pub fn has_errors(&self) -> bool {
        self.errors().next().is_some()
    }
}

impl fmt::Display for Report {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            f,
            "# verify {} kernel, {}: {} instructions, {} errors, {} warnings{}",
            self.kernel,
            self.arch,
            self.instructions,
            self.errors().count(),
            self.warnings().count(),
            if self.clobber_check {
                ""
            } else {
                " (no clobber check: compiled without `verify`)"
            }
        )?;
        for x in &self.findings {
            writeln!(
                f,
                "{} {:x}: {}    # {}",
                if x.error { "error" } else { "warning" },
                x.pc,
                x.message,
                x.insn
            )?;
        }
        if !self.constants.is_empty() {
            let mir: HashSet<&str> = self
                .constants
                .iter()
                .filter_map(|x| x.message.rsplit_once("(MIR instruction ").map(|m| m.1))
                .collect();
            writeln!(
                f,
                "# constants: {} operations on constants ({} MIR instructions)",
                self.constants.len(),
                mir.len()
            )?;
        }
        for x in &self.constants {
            writeln!(f, "note {:x}: {}    # {}", x.pc, x.message, x.insn)?;
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------------
// places and effects

/// a place that holds a value
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
enum Place {
    /// an FP/vector register
    F(u8),
    /// an AVX-512 mask register
    K(u8),
    /// a tracked general register (the base registers are not tracked)
    G(u8),
    /// an 8-byte granule of `Mem` (byte offset / 8)
    Mem(i64),
    /// an 8-byte granule of the stack frame (`STACK`-relative)
    Stack(i64),
    /// memory read through an address the analysis does not follow (an index register,
    /// compress mode's argument slots): any granule (`Insn::reads_any`; never interned)
    AnyMem,
}

/// where control goes after an instruction
#[derive(Clone, Debug, PartialEq, Eq, Default)]
enum Flow {
    #[default]
    Next,
    /// an unconditional jump
    Jump(usize),
    /// a conditional branch (or the next instruction)
    Branch(usize),
    /// a call of code in the kernel (a funclet)
    Call(usize),
    /// a call of a function outside the kernel: `_func_<op>_` (the op), or `None`
    External(Option<String>),
    /// a funclet's return
    Ret,
}

#[derive(Clone, Debug, Default)]
struct Effects {
    reads: Vec<Place>,
    /// written whole
    writes: Vec<Place>,
    /// written in part (the rest kept): valid after, the old value live before
    merges: Vec<Place>,
    flow: Flow,
    /// a write to memory that is never written (parameters, constants)
    read_only_write: bool,
    /// a write to memory at an address not followed (constant tracking: any granule)
    writes_any: bool,
    /// the value the first operand, a general register, gets, when known: a constant or an
    /// address in a region (`lea rdi, [rbx+0x20]`, `add x9, x24, #1152`)
    defines: Option<Sym>,
}

/// a memory region
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Region {
    Mem,
    Stack,
    /// the parameters (read-only, not constants)
    Params,
    /// the constant pool (read-only)
    Consts,
    /// the machine stack (`sp`, ARM and RISC-V: the return address saved around calls), below
    /// the kernel's frame: not tracked
    Machine,
}

/// a known value of a general register
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Sym {
    Const(i64),
    Addr(Region, i64),
}

impl Sym {
    fn plus(self, o: Sym) -> Option<Sym> {
        match (self, o) {
            (Sym::Const(a), Sym::Const(b)) => Some(Sym::Const(a.wrapping_add(b))),
            (Sym::Addr(r, a), Sym::Const(b)) | (Sym::Const(b), Sym::Addr(r, a)) => {
                Some(Sym::Addr(r, a.wrapping_add(b)))
            }
            _ => None,
        }
    }
}

/// the memory operand at `ofs` from a register of value `base` (None: not tracked)
fn mem_operand(base: Option<Sym>, ofs: i64, width: usize, addr: Vec<Place>) -> Opnd {
    match base {
        Some(Sym::Addr(Region::Mem, o)) => Opnd::Mem {
            places: granules(Place::Mem, o + ofs, width),
            addr,
            read_only: false,
            pool: false,
        },
        Some(Sym::Addr(Region::Stack, o)) => Opnd::Mem {
            places: granules(Place::Stack, o + ofs, width),
            addr,
            read_only: false,
            pool: false,
        },
        Some(Sym::Addr(r @ (Region::Params | Region::Consts), _)) => Opnd::Mem {
            places: vec![],
            addr,
            read_only: true,
            pool: r == Region::Consts,
        },
        _ => Opnd::Mem {
            places: vec![],
            addr,
            read_only: false,
            pool: false,
        },
    }
}

/// an operand: a register (with what it covers), memory, an immediate or a target
#[derive(Clone, Debug, PartialEq)]
enum Opnd {
    Reg(Place),
    /// a register written in part (an element, `v1.d[1]`; a masked AVX-512 destination)
    Part(Place),
    /// memory: the granules it covers (empty: memory that is not tracked), the registers its
    /// address reads, whether it is read-only
    Mem {
        places: Vec<Place>,
        addr: Vec<Place>,
        read_only: bool,
        /// the constant pool (read-only): constants, not parameters
        pool: bool,
    },
    /// a base register (not tracked), an immediate, a condition, ...
    None,
    Target(usize),
}

impl Opnd {
    fn places_read(&self, out: &mut Vec<Place>) {
        match self {
            Opnd::Reg(p) | Opnd::Part(p) => out.push(*p),
            Opnd::Mem {
                places,
                addr,
                read_only,
                ..
            } => {
                if places.is_empty() && !read_only {
                    out.push(Place::AnyMem);
                }
                out.extend(places);
                out.extend(addr);
            }
            _ => {}
        }
    }

    /// the effects of writing this operand
    fn write(&self, e: &mut Effects) {
        match self {
            Opnd::Reg(p) => e.writes.push(*p),
            Opnd::Part(p) => e.merges.push(*p),
            Opnd::Mem {
                places,
                addr,
                read_only,
                ..
            } => {
                e.writes.extend(places);
                e.reads.extend(addr);
                e.read_only_write |= *read_only;
                e.writes_any |= places.is_empty() && !*read_only;
            }
            _ => {}
        }
    }
}

/// `Config::verify`'s trace labels `@mir:<index>:<registers>`, sorted by offset: (pc, MIR
/// index, the FP registers the instruction defines; None for instructions not checked)
fn mir_marks(labels: &[(usize, String)]) -> Vec<(usize, usize, Option<Vec<u8>>)> {
    let mut marks = Vec::new();
    for (pc, name) in labels {
        let Some(rest) = name.strip_prefix("@mir:") else {
            continue;
        };
        let Some((k, defs)) = rest.split_once(':') else {
            continue;
        };
        let Ok(k) = k.parse::<usize>() else { continue };
        let defs = if defs == "*" {
            None
        } else {
            Some(
                defs.split(',')
                    .filter_map(|d| d.parse::<u8>().ok())
                    .collect(),
            )
        };
        marks.push((*pc, k, defs));
    }
    marks.sort_by_key(|m| (m.0, m.1));
    marks
}

/// memory granules [`ofs`, `ofs` + `width`) of a region
fn granules(make: fn(i64) -> Place, ofs: i64, width: usize) -> Vec<Place> {
    let first = ofs.div_euclid(8);
    let last = (ofs + width.max(1) as i64 - 1).div_euclid(8);
    (first..=last).map(make).collect()
}

/// An architecture: its operand syntax and the rules of its instructions.
trait Arch {
    /// the effects of `mn ops` (`ops` parsed by `operand`); `state` carries what a call needs
    /// (the function a register holds)
    fn effects(
        &self,
        mn: &str,
        ops: &[Opnd],
        raw: &[&str],
        refers: Option<&str>,
        state: &mut ArchState,
    ) -> Result<Effects>;
    /// an operand; `width` is the memory width implied by the instruction, if any
    fn operand(&self, text: &str, width: usize, state: &ArchState) -> Result<Opnd>;
    /// the region a base register points to (`MEM`, `STACK`, `PARAMS`, the constants)
    fn base_region(&self, name: &str) -> Option<Region>;
    /// whether a general register takes an integer argument (a pointer) in calls
    fn is_arg_gpr(&self, name: &str) -> bool;
    /// whether `mn` copies a value (loads, stores, moves, broadcasts, lane inserts): constant
    /// tracking counts the other instructions computing constants from constants as foldable
    fn is_move(&self, mn: &str) -> bool;
    /// the known value of a general register
    fn value(&self, name: &str, state: &ArchState) -> Option<Sym> {
        if let Some(r) = self.base_region(name) {
            return Some(Sym::Addr(r, 0));
        }
        if matches!(name, "zero" | "xzr" | "wzr") {
            return Some(Sym::Const(0));
        }
        state.sym.get(name).copied()
    }
    /// the registers a call clobbers (`slot_bytes`: SIMD kernels lose the upper halves of the
    /// callee-saved registers too)
    fn clobbered(&self, place: Place, slot_bytes: usize) -> bool;
    /// the FP registers that take the arguments and return the results
    fn arg(&self, k: usize) -> Place;
    /// the general register that returns an integer result (a kernel's status)
    fn int_result(&self) -> Place;
    /// the registers valid at `@body`: callee-saved registers no allocation pool uses, which hold
    /// the caller's values (a generator may save and restore one to use it as scratch)
    fn entry_valid(&self) -> Vec<Place> {
        vec![]
    }
    fn name(&self, place: Place) -> String;
    /// the memory width an instruction implies (ARM/RISC-V: from the register), for `operand`
    fn width(&self, mn: &str, raw: &[&str]) -> usize;
}

#[derive(Default)]
struct ArchState {
    /// the function last loaded into a general register, by name (ARM `blr x9`, RISC-V `jalr t0`)
    func_in: HashMap<String, String>,
    /// the known values of general registers, by name (straight-line: cleared at labels and calls)
    sym: HashMap<String, Sym>,
}

/// the operand texts of an instruction (commas at the top level: not inside `[]`, `{}`, `()`)
fn split_operands(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut depth = 0i32;
    let mut cur = String::new();
    for c in s.chars() {
        match c {
            '[' | '{' | '(' => depth += 1,
            ']' | '}' | ')' => depth -= 1,
            _ => {}
        }
        if c == ',' && depth == 0 {
            out.push(cur.trim().to_string());
            cur.clear();
        } else {
            cur.push(c);
        }
    }
    if !cur.trim().is_empty() {
        out.push(cur.trim().to_string());
    }
    out
}

fn parse_int(s: &str) -> Option<i64> {
    let s = s.trim();
    let (neg, s) = match s.strip_prefix('-') {
        Some(r) => (true, r),
        None => (false, s.strip_prefix('+').unwrap_or(s)),
    };
    // hexadecimal: a bit pattern, up to 64 bits (`movabs rcx, 0x80b6802c7d48561c`: the slot numbers
    // packed for a compressed program's `_ultra` funclet calls)
    let v = if let Some(h) = s.strip_prefix("0x") {
        u64::from_str_radix(h, 16).ok()? as i64
    } else {
        s.parse::<i64>().ok()?
    };
    Some(if neg { v.wrapping_neg() } else { v })
}

// ---------------------------------------------------------------------------------------------
// x86-64

struct X86;

const X86_GPR: [&str; 16] = [
    "rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi", "r8", "r9", "r10", "r11", "r12", "r13",
    "r14", "r15",
];
/// not tracked: rbx (STACK), rsp, rbp, r12 (IDX), r13 (MEM), r14 (STATES), r15 (PARAMS)
const X86_BASE: [u8; 7] = [3, 4, 5, 12, 13, 14, 15];

fn x86_gpr(s: &str) -> Option<u8> {
    if let Some(k) = X86_GPR.iter().position(|r| *r == s) {
        return Some(k as u8);
    }
    let low = [
        ("eax", 0),
        ("ecx", 1),
        ("edx", 2),
        ("ebx", 3),
        ("esp", 4),
        ("ebp", 5),
        ("esi", 6),
        ("edi", 7),
        ("ax", 0),
        ("cx", 1),
        ("dx", 2),
        ("bx", 3),
        ("si", 6),
        ("di", 7),
        ("al", 0),
        ("cl", 1),
        ("dl", 2),
        ("bl", 3),
        ("sil", 6),
        ("dil", 7),
    ];
    if let Some((_, k)) = low.iter().find(|(n, _)| *n == s) {
        return Some(*k);
    }
    let r = s.strip_prefix('r')?;
    let digits: String = r.chars().take_while(|c| c.is_ascii_digit()).collect();
    let rest = &r[digits.len()..];
    let k: u8 = digits.parse().ok()?;
    (k < 16 && matches!(rest, "d" | "w" | "b")).then_some(k)
}

fn x86_width(prefix: &str) -> usize {
    match prefix {
        "byte" => 1,
        "word" => 2,
        "dword" => 4,
        "qword" => 8,
        "xmmword" => 16,
        "ymmword" => 32,
        "zmmword" => 64,
        _ => 8,
    }
}

/// the value of `[base+X]` (no index), as `lea` computes it
fn x86_address(m: &str, arch: &X86, state: &ArchState) -> Option<Sym> {
    let inside = m.trim().strip_prefix('[')?.strip_suffix(']')?;
    let k = inside.find(['+', '-']).unwrap_or(inside.len());
    let base = arch.value(&inside[..k], state)?;
    let disp = if k == inside.len() {
        0
    } else {
        parse_int(&inside[k..])?
    };
    base.plus(Sym::Const(disp))
}

impl X86 {
    fn reg(&self, s: &str) -> Option<Place> {
        for (p, kind) in [("xmm", 0), ("ymm", 0), ("zmm", 0), ("k", 1)] {
            if let Some(n) = s.strip_prefix(p).and_then(|n| n.parse::<u8>().ok()) {
                return Some(if kind == 0 { Place::F(n) } else { Place::K(n) });
            }
        }
        x86_gpr(s).map(Place::G)
    }

    fn gpr_place(&self, k: u8) -> Option<Place> {
        (!X86_BASE.contains(&k)).then_some(Place::G(k))
    }
}

impl Arch for X86 {
    fn width(&self, _mn: &str, _raw: &[&str]) -> usize {
        8
    }

    fn base_region(&self, name: &str) -> Option<Region> {
        match name {
            "r13" => Some(Region::Mem),
            "rbx" => Some(Region::Stack),
            "r15" => Some(Region::Params),
            _ => None,
        }
    }

    fn is_move(&self, mn: &str) -> bool {
        [
            "mov",
            "vmov",
            "vbroadcast",
            "vpbroadcast",
            "lea",
            "vinsert",
            "vextract",
            "vunpck",
            "unpck",
            "vperm",
            "vshuf",
            "shuf",
            "kmov",
            "push",
            "pop",
        ]
        .iter()
        .any(|p| mn.starts_with(p))
    }

    fn is_arg_gpr(&self, name: &str) -> bool {
        if cfg!(target_family = "windows") {
            matches!(name, "rcx" | "rdx" | "r8" | "r9")
        } else {
            matches!(name, "rdi" | "rsi" | "rdx" | "rcx" | "r8" | "r9")
        }
    }

    fn operand(&self, text: &str, _width: usize, state: &ArchState) -> Result<Opnd> {
        let t = text.trim();
        if t.starts_with('@') {
            let a = t[1..]
                .parse::<usize>()
                .map_err(|_| anyhow!("target `{t}`"))?;
            return Ok(Opnd::Target(a));
        }
        if let Some(open) = t.find('[') {
            let close = t
                .rfind(']')
                .ok_or_else(|| anyhow!("memory operand `{t}`"))?;
            let prefix = t[..open].trim().trim_end_matches("ptr").trim();
            let width = x86_width(prefix);
            let inside = &t[open + 1..close];
            let mut base = None;
            let mut index = None;
            let mut disp = 0i64;
            let mut rip = false;
            // terms separated by + and - (keep the sign with the term)
            let mut terms = Vec::new();
            let mut cur = String::new();
            for c in inside.chars() {
                if (c == '+' || c == '-') && !cur.is_empty() {
                    terms.push(cur.clone());
                    cur.clear();
                }
                cur.push(c);
            }
            terms.push(cur);
            for term in terms {
                let term = term.trim();
                let body = term.trim_start_matches('+');
                if body == "rip" {
                    rip = true;
                } else if body.starts_with('@') {
                    // a symbolic rip-relative target
                } else if let Some(v) = parse_int(term) {
                    disp += v;
                } else if let Some((r, _)) = body.split_once('*') {
                    index = Some(x86_gpr(r).ok_or_else(|| anyhow!("index `{r}`"))?);
                } else {
                    let r = x86_gpr(body).ok_or_else(|| anyhow!("base `{body}`"))?;
                    if base.is_none() {
                        base = Some(r);
                    } else {
                        index = Some(r);
                    }
                }
            }
            let mut addr = Vec::new();
            for r in [base, index].into_iter().flatten() {
                if let Some(p) = self.gpr_place(r) {
                    addr.push(p);
                }
            }
            if rip {
                return Ok(Opnd::Mem {
                    places: vec![],
                    addr,
                    read_only: true,
                    pool: true,
                });
            }
            return Ok(match (base, index) {
                (Some(b), None) => {
                    mem_operand(self.value(X86_GPR[b as usize], state), disp, width, addr)
                }
                _ => Opnd::Mem {
                    places: vec![],
                    addr,
                    read_only: false,
                    pool: false,
                },
            });
        }
        // a register, maybe with an AVX-512 mask: `zmm1{k2}`, `zmm1{k2}{z}`
        let (name, deco) = match t.find('{') {
            Some(k) => (&t[..k], &t[k..]),
            None => (t, ""),
        };
        if let Some(p) = self.reg(name) {
            if let Some(g) = match p {
                Place::G(k) => Some(k),
                _ => None,
            } {
                if X86_BASE.contains(&g) {
                    return Ok(Opnd::None);
                }
            }
            if deco.contains("{k") && !deco.contains("{z}") {
                return Ok(Opnd::Part(p));
            }
            return Ok(Opnd::Reg(p));
        }
        if t == "rip" || parse_int(t).is_some() {
            return Ok(Opnd::None);
        }
        Err(anyhow!("operand `{t}`"))
    }

    fn effects(
        &self,
        mn: &str,
        ops: &[Opnd],
        raw: &[&str],
        refers: Option<&str>,
        state: &mut ArchState,
    ) -> Result<Effects> {
        let mut e = Effects::default();
        let read_all = |e: &mut Effects, from: usize| {
            for o in &ops[from.min(ops.len())..] {
                o.places_read(&mut e.reads);
            }
        };
        // masks of a masked destination are read
        for (k, r) in raw.iter().enumerate() {
            if k == 0
                && let Some(i) = r.find("{k")
            {
                let m = &r[i + 2..];
                if let Some(n) = m.split('}').next().and_then(|n| n.parse::<u8>().ok()) {
                    e.reads.push(Place::K(n));
                }
            }
        }

        let same_regs = ops.len() >= 2
            && ops[1..]
                .iter()
                .all(|o| matches!(o, Opnd::Reg(_)) && o == &ops[ops.len() - 1])
            && matches!(&ops[0], Opnd::Reg(_));

        match mn {
            "nop" | "vzeroupper" | "prefetchnta" | "prefetcht0" | "prefetcht1" | "prefetcht2" => {
                for o in ops {
                    if let Opnd::Mem { addr, .. } = o {
                        e.reads.extend(addr);
                    }
                }
            }
            "ret" => e.flow = Flow::Ret,
            "jmp" => match ops.first() {
                Some(Opnd::Target(t)) => e.flow = Flow::Jump(*t),
                _ => return Err(anyhow!("indirect jump")),
            },
            "call" => match ops.first() {
                Some(Opnd::Target(t)) => e.flow = Flow::Call(*t),
                Some(Opnd::Mem { addr, .. }) => {
                    e.reads.extend(addr);
                    let op = refers
                        .and_then(|l| {
                            l.strip_prefix("_func_")
                                .or_else(|| l.strip_prefix("_simd_"))
                        })
                        .and_then(|l| l.strip_suffix('_'))
                        .map(|s| s.to_string());
                    e.flow = Flow::External(op);
                }
                Some(o @ Opnd::Reg(_)) => {
                    o.places_read(&mut e.reads);
                    e.flow = Flow::External(None);
                }
                _ => return Err(anyhow!("call operand")),
            },
            _ if mn.starts_with('j') => match ops.first() {
                Some(Opnd::Target(t)) => e.flow = Flow::Branch(*t),
                _ => return Err(anyhow!("indirect branch")),
            },
            "push" => read_all(&mut e, 0),
            "pop" => ops[0].write(&mut e),
            "cmp" | "test" | "ucomisd" | "vucomisd" | "comisd" | "vcomisd" | "vucomiss"
            | "vcomiss" => read_all(&mut e, 0),
            // zeroing idioms
            "xor" | "sub" | "vxorpd" | "vxorps" | "xorpd" | "xorps" | "pxor" | "vpxor"
            | "vpxorq" | "vpxord"
                if same_regs =>
            {
                ops[0].write(&mut e)
            }
            // the low lanes of the destination kept (packing the parts of a complex number, a
            // vector built from halves): a partial write
            "vunpcklpd" | "vunpcklps" | "vinsertf128" | "vinsertf64x4" | "vinserti128"
                if ops.len() >= 3
                    && matches!(&ops[0], Opnd::Reg(_))
                    && ops[0] == ops[1]
                    && (mn.starts_with("vunpck") || raw.get(3).is_some_and(|i| *i != "0")) =>
            {
                read_all(&mut e, 1);
                if let Opnd::Reg(p) = &ops[0] {
                    e.merges.push(*p);
                }
            }
            // the legacy (non-VEX) packed logical operations with a 16-byte memory source: only
            // the SSE generator (`amd/sse.rs`, scalar only) emits them, `andnpd` from its 8-byte
            // `SCRATCH` slot (`binop_nc!`), whose upper half is don't-care: the low granule is read
            "andpd" | "andnpd" | "orpd" | "xorpd"
                if ops.len() == 2
                    && matches!(&ops[1], Opnd::Mem { places, .. } if places.len() == 2) =>
            {
                ops[0].places_read(&mut e.reads);
                if let Opnd::Mem { places, addr, .. } = &ops[1] {
                    e.reads.push(places[0]);
                    e.reads.extend(addr);
                }
                ops[0].write(&mut e);
            }
            "lea" => {
                if let Some(Opnd::Mem { addr, .. }) = ops.get(1) {
                    e.reads.extend(addr);
                }
                e.defines = raw.get(1).and_then(|m| x86_address(m, self, state));
                ops[0].write(&mut e);
            }
            // a scalar result merged into the upper lanes of the first source: only the second
            // source is read
            "vmovsd" | "vmovss" | "vsqrtsd" | "vsqrtss" | "vroundsd" | "vroundss"
            | "vrndscalesd" | "vrndscaless" | "vcvtsi2sd" | "vcvtsi2ss"
                if ops.len() >= 3 =>
            {
                ops[2].places_read(&mut e.reads);
                ops[0].write(&mut e);
            }
            // the destination is read too: FMA, two-operand forms, conditional moves, inserts of
            // the legacy encoding
            _ if mn.starts_with("vpternlog")
                || mn.starts_with("vfmadd")
                || mn.starts_with("vfmsub")
                || mn.starts_with("vfnmadd")
                || mn.starts_with("vfnmsub")
                || mn.starts_with("cmov")
                || (!mn.starts_with('v')
                    && ops.len() == 2
                    && matches!(
                        mn,
                        "add"
                            | "sub"
                            | "and"
                            | "or"
                            | "xor"
                            | "shl"
                            | "shr"
                            | "sar"
                            | "adc"
                            | "sbb"
                            | "imul"
                            | "addsd"
                            | "subsd"
                            | "mulsd"
                            | "divsd"
                            | "minsd"
                            | "maxsd"
                            | "andpd"
                            | "andnpd"
                            | "orpd"
                            | "xorpd"
                            | "andps"
                            | "orps"
                            | "xorps"
                            | "addss"
                            | "subss"
                            | "mulss"
                            | "divss"
                            | "psllq"
                            | "psrlq"
                            | "addpd"
                            | "subpd"
                            | "mulpd"
                            | "divpd"
                    ))
                || mn.starts_with("cmp") && !mn.starts_with("cmpx") && ops.len() == 2 =>
            {
                read_all(&mut e, 0);
                ops[0].write(&mut e);
            }
            "inc" | "dec" | "neg" | "not" => {
                read_all(&mut e, 0);
                ops[0].write(&mut e);
            }
            "kmovw" | "kmovb" | "kmovq" | "knotw" | "knotb" => {
                read_all(&mut e, 1);
                ops[0].write(&mut e);
            }
            _ => {
                // the general form: the first operand is written, the others read
                if ops.is_empty() {
                    return Err(anyhow!("no rule"));
                }
                read_all(&mut e, 1);
                ops[0].write(&mut e);
            }
        }
        Ok(e)
    }

    fn clobbered(&self, place: Place, _slot_bytes: usize) -> bool {
        match place {
            // System V: every vector and mask register; Win64 keeps the low 128 bits of
            // xmm6-xmm15, which symjit's kernels do not rely on across calls
            Place::F(_) | Place::K(_) => true,
            Place::G(k) => matches!(k, 0 | 1 | 2 | 6 | 7 | 8 | 9 | 10 | 11),
            _ => false,
        }
    }

    fn arg(&self, k: usize) -> Place {
        Place::F(k as u8)
    }

    fn int_result(&self) -> Place {
        Place::G(0)
    }

    fn name(&self, place: Place) -> String {
        match place {
            Place::F(n) => format!("xmm{n}"),
            Place::K(n) => format!("k{n}"),
            Place::G(n) => X86_GPR[n as usize].to_string(),
            _ => String::new(),
        }
    }
}

// ---------------------------------------------------------------------------------------------
// AArch64

struct Arm;

/// not tracked: x12 (COUNTER), x15 (LR2), x19-x25 (MEM, PARAMS, STATES, IDX, CALL, STACK,
/// CONSTS), x29 (FP), x30 (LR), x31 (sp/zr)
fn arm_base(k: u8) -> bool {
    matches!(k, 12 | 15 | 19..=25 | 29..=31)
}

impl Arm {
    /// a register: (place, the bytes it holds, whether it is an element)
    fn reg(&self, s: &str) -> Option<(Place, usize, bool)> {
        let s = s.trim();
        if matches!(s, "sp" | "xzr" | "wzr") {
            return Some((Place::G(31), 8, false));
        }
        let (kind, rest) = s.split_at(1);
        let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
        if digits.is_empty() {
            return None;
        }
        let n: u8 = digits.parse().ok()?;
        let tail = &rest[digits.len()..];
        match kind {
            "x" if tail.is_empty() => Some((Place::G(n), 8, false)),
            "w" if tail.is_empty() => Some((Place::G(n), 4, false)),
            "d" if tail.is_empty() => Some((Place::F(n), 8, false)),
            "s" if tail.is_empty() => Some((Place::F(n), 4, false)),
            "h" if tail.is_empty() => Some((Place::F(n), 2, false)),
            "b" if tail.is_empty() => Some((Place::F(n), 1, false)),
            "q" if tail.is_empty() => Some((Place::F(n), 16, false)),
            "v" => {
                // v1.2d, v1.16b, v1.d[1]
                let elem = tail.contains('[');
                Some((Place::F(n), 16, elem))
            }
            _ => None,
        }
    }
}

impl Arch for Arm {
    fn width(&self, mn: &str, raw: &[&str]) -> usize {
        let one = raw
            .first()
            .and_then(|r| self.reg(r))
            .map(|(_, w, _)| w)
            .unwrap_or(8);
        if mn == "ldp" || mn == "stp" {
            2 * one
        } else if mn == "ld1r" {
            8
        } else {
            one
        }
    }

    fn base_region(&self, name: &str) -> Option<Region> {
        match name {
            "x19" => Some(Region::Mem),
            "x24" => Some(Region::Stack),
            "sp" => Some(Region::Machine),
            "x20" => Some(Region::Params),
            "x25" => Some(Region::Consts),
            _ => None,
        }
    }

    fn is_arg_gpr(&self, name: &str) -> bool {
        matches!(name, "x0" | "x1" | "x2" | "x3" | "x4" | "x5" | "x6" | "x7")
    }

    fn is_move(&self, mn: &str) -> bool {
        matches!(
            mn,
            "ldr"
                | "ldur"
                | "ldp"
                | "ld1"
                | "ld1r"
                | "str"
                | "stur"
                | "stp"
                | "st1"
                | "fmov"
                | "mov"
                | "movi"
                | "movz"
                | "movk"
                | "movn"
                | "adr"
                | "adrp"
                | "dup"
                | "ins"
                | "umov"
                | "zip1"
                | "zip2"
                | "trn1"
                | "trn2"
                | "ext"
        )
    }

    fn operand(&self, text: &str, width: usize, state: &ArchState) -> Result<Opnd> {
        let t = text.trim();
        if t.starts_with('@') {
            let a = t[1..]
                .parse::<usize>()
                .map_err(|_| anyhow!("target `{t}`"))?;
            return Ok(Opnd::Target(a));
        }
        if t.starts_with('#') || t.starts_with('{') && !t.contains('v') {
            return Ok(Opnd::None);
        }
        if let Some(inner) = t.strip_prefix('{').and_then(|r| r.strip_suffix('}')) {
            // a register list: `{v0.2d}`
            return self.operand(inner, width, state);
        }
        if t.starts_with('[') {
            let open = 0;
            let close = t.find(']').ok_or_else(|| anyhow!("memory `{t}`"))?;
            let inside = &t[open + 1..close];
            let parts: Vec<&str> = inside.split(',').map(|p| p.trim()).collect();
            let (base, _, _) = self
                .reg(parts[0])
                .ok_or_else(|| anyhow!("base `{}`", parts[0]))?;
            let base = match base {
                Place::G(k) => k,
                _ => return Err(anyhow!("base `{}`", parts[0])),
            };
            let mut ofs = 0i64;
            let mut addr = Vec::new();
            if !arm_base(base) {
                addr.push(Place::G(base));
            }
            for p in &parts[1..] {
                if let Some(v) = p.strip_prefix('#').and_then(parse_int) {
                    ofs += v;
                } else if p.starts_with('@') || p.starts_with('#') {
                    // a symbolic :lo12:
                } else if let Some((r, _, _)) = self.reg(p.split_whitespace().next().unwrap_or(""))
                {
                    if let Place::G(k) = r
                        && !arm_base(k)
                    {
                        addr.push(r);
                    }
                    // indexed: not tracked
                    return Ok(Opnd::Mem {
                        places: vec![],
                        addr,
                        read_only: false,
                        pool: false,
                    });
                }
            }
            if t.ends_with('!') || t[close + 1..].contains(',') {
                // pre-/post-index (prologue/epilogue only)
                return Ok(Opnd::Mem {
                    places: vec![],
                    addr,
                    read_only: false,
                    pool: false,
                });
            }
            return Ok(mem_operand(self.value(parts[0], state), ofs, width, addr));
        }
        if let Some((p, _, elem)) = self.reg(t) {
            if let Place::G(k) = p
                && arm_base(k)
            {
                return Ok(Opnd::None);
            }
            return Ok(if elem { Opnd::Part(p) } else { Opnd::Reg(p) });
        }
        // conditions (eq, ne, ...), shifts (lsl #3), immediates
        Ok(Opnd::None)
    }

    fn effects(
        &self,
        mn: &str,
        ops: &[Opnd],
        raw: &[&str],
        refers: Option<&str>,
        state: &mut ArchState,
    ) -> Result<Effects> {
        let mut e = Effects::default();
        let read_all = |e: &mut Effects, from: usize| {
            for o in &ops[from.min(ops.len())..] {
                o.places_read(&mut e.reads);
            }
        };
        match mn {
            "nop" => {}
            "ret" => e.flow = Flow::Ret,
            "b" => match ops.first() {
                Some(Opnd::Target(t)) => e.flow = Flow::Jump(*t),
                _ => return Err(anyhow!("branch target")),
            },
            "bl" => match ops.first() {
                Some(Opnd::Target(t)) => e.flow = Flow::Call(*t),
                _ => return Err(anyhow!("call target")),
            },
            "blr" => {
                read_all(&mut e, 0);
                let op = raw.first().and_then(|r| state.func_in.get(*r)).cloned();
                e.flow = Flow::External(op);
            }
            "cbz" | "cbnz" | "tbz" | "tbnz" => {
                read_all(&mut e, 0);
                match ops.last() {
                    Some(Opnd::Target(t)) => e.flow = Flow::Branch(*t),
                    _ => return Err(anyhow!("branch target")),
                }
            }
            _ if mn.starts_with("b.") => match ops.first() {
                Some(Opnd::Target(t)) => e.flow = Flow::Branch(*t),
                _ => return Err(anyhow!("branch target")),
            },
            "str" | "stp" | "st1" => {
                let n = ops.len() - 1;
                for o in &ops[..n] {
                    o.places_read(&mut e.reads);
                }
                ops[n].write(&mut e);
            }
            "ldr" | "ld1r" => {
                ops[1].places_read(&mut e.reads);
                ops[0].write(&mut e);
            }
            "ldp" => {
                ops[2].places_read(&mut e.reads);
                ops[0].write(&mut e);
                ops[1].write(&mut e);
            }
            "fcmp" | "cmp" | "cmn" | "tst" | "fccmp" => read_all(&mut e, 0),
            // the destination is read too
            "fmla" | "fmls" | "fcmla" | "bsl" | "bit" | "bif" | "movk" => {
                read_all(&mut e, 0);
                e.merges.extend(match &ops[0] {
                    Opnd::Reg(p) | Opnd::Part(p) => vec![*p],
                    _ => vec![],
                });
            }
            "eor" | "sub"
                if ops.len() == 3 && matches!(&ops[0], Opnd::Reg(_)) && ops[1] == ops[2] =>
            {
                ops[0].write(&mut e)
            }
            _ => {
                if ops.is_empty() {
                    return Err(anyhow!("no rule"));
                }
                read_all(&mut e, 1);
                ops[0].write(&mut e);
            }
        }
        // the values of general registers: addresses and constants
        let arm_shift = |t: &str| -> Option<i64> {
            t.trim()
                .strip_prefix("lsl")
                .map(str::trim)
                .and_then(|n| n.strip_prefix('#'))
                .and_then(parse_int)
                .filter(|n| (0..64).contains(n))
        };
        let arm_value = |r: &str| -> Option<Sym> {
            match r.strip_prefix('#') {
                Some(imm) => parse_int(imm).map(Sym::Const),
                None => self.value(r, state),
            }
        };
        if raw.first().is_some_and(|r| r.starts_with('x')) {
            e.defines = match (mn, raw.len()) {
                ("add", 3) => arm_value(raw[1])
                    .zip(arm_value(raw[2]))
                    .and_then(|(a, b)| a.plus(b)),
                ("sub", 3) => arm_value(raw[1])
                    .zip(arm_value(raw[2]))
                    .and_then(|(a, b)| match b {
                        Sym::Const(c) => a.plus(Sym::Const(-c)),
                        _ => None,
                    }),
                // a shifted register (`add x9, x24, x9, lsl #4`: a slot index times its size)
                ("add", 4) => arm_value(raw[1])
                    .zip(arm_value(raw[2]).zip(arm_shift(raw[3])))
                    .and_then(|(a, (b, s))| match b {
                        Sym::Const(c) => a.plus(Sym::Const(c << s)),
                        _ => None,
                    }),
                ("mov" | "movz", 2) => arm_value(raw[1]),
                ("movz", 3) => match (arm_value(raw[1]), arm_shift(raw[2])) {
                    (Some(Sym::Const(c)), Some(s)) => Some(Sym::Const(c << s)),
                    _ => None,
                },
                _ => None,
            };
        }
        // the function a register holds, for `blr`
        if let Some(r) = raw.first()
            && r.starts_with('x')
            && !matches!(
                mn,
                "str" | "stp" | "blr" | "cmp" | "tst" | "cbz" | "cbnz" | "tbz" | "tbnz"
            )
        {
            match refers.and_then(|l| {
                l.strip_prefix("_func_")
                    .or_else(|| l.strip_prefix("_simd_"))
            }) {
                Some(op) if mn == "ldr" => {
                    state
                        .func_in
                        .insert(r.to_string(), op.trim_end_matches('_').to_string());
                }
                _ if mn != "adrp" => {
                    state.func_in.remove(*r);
                }
                _ => {}
            }
        }
        Ok(e)
    }

    fn clobbered(&self, place: Place, slot_bytes: usize) -> bool {
        match place {
            // AAPCS64: v8-v15 keep their low 64 bits only
            Place::F(n) => !(8..16).contains(&n) || slot_bytes > 8,
            Place::G(k) => k <= 18,
            _ => false,
        }
    }

    fn arg(&self, k: usize) -> Place {
        Place::F(k as u8)
    }

    fn int_result(&self) -> Place {
        Place::G(0)
    }

    fn name(&self, place: Place) -> String {
        match place {
            Place::F(n) => format!("v{n}"),
            Place::G(n) => format!("x{n}"),
            Place::K(n) => format!("k{n}"),
            _ => String::new(),
        }
    }
}

// ---------------------------------------------------------------------------------------------
// RISC-V

struct Riscv;

const RV_X: [&str; 32] = [
    "zero", "ra", "sp", "gp", "tp", "t0", "t1", "t2", "s0", "s1", "a0", "a1", "a2", "a3", "a4",
    "a5", "a6", "a7", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9", "s10", "s11", "t3", "t4",
    "t5", "t6",
];
const RV_F: [&str; 32] = [
    "ft0", "ft1", "ft2", "ft3", "ft4", "ft5", "ft6", "ft7", "fs0", "fs1", "fa0", "fa1", "fa2",
    "fa3", "fa4", "fa5", "fa6", "fa7", "fs2", "fs3", "fs4", "fs5", "fs6", "fs7", "fs8", "fs9",
    "fs10", "fs11", "ft8", "ft9", "ft10", "ft11",
];
/// not tracked: zero, ra, sp, gp, tp, s0 (fp), s1-s5 (MEM, STATES, IDX, PARAMS, STACK)
fn rv_base(k: u8) -> bool {
    matches!(k, 0..=4 | 8 | 9 | 18..=21)
}

impl Riscv {
    fn reg(&self, s: &str) -> Option<Place> {
        if let Some(k) = RV_X.iter().position(|r| *r == s) {
            return Some(Place::G(k as u8));
        }
        RV_F.iter().position(|r| *r == s).map(|k| Place::F(k as u8))
    }
}

impl Arch for Riscv {
    fn width(&self, _mn: &str, _raw: &[&str]) -> usize {
        8
    }

    fn base_region(&self, name: &str) -> Option<Region> {
        match name {
            "s1" => Some(Region::Mem),
            "s5" => Some(Region::Stack),
            "sp" => Some(Region::Machine),
            "s4" => Some(Region::Params),
            _ => None,
        }
    }

    fn is_arg_gpr(&self, name: &str) -> bool {
        matches!(name, "a0" | "a1" | "a2" | "a3" | "a4" | "a5" | "a6" | "a7")
    }

    fn is_move(&self, mn: &str) -> bool {
        matches!(
            mn,
            "fld"
                | "fsd"
                | "ld"
                | "sd"
                | "lw"
                | "sw"
                | "fmv.d"
                | "fmv.d.x"
                | "fmv.x.d"
                | "mv"
                | "li"
                | "lui"
                | "auipc"
        )
    }

    fn operand(&self, text: &str, width: usize, state: &ArchState) -> Result<Opnd> {
        let t = text.trim();
        if t.starts_with('@') {
            let a = t[1..]
                .parse::<usize>()
                .map_err(|_| anyhow!("target `{t}`"))?;
            return Ok(Opnd::Target(a));
        }
        if let Some(open) = t.find('(') {
            let close = t.find(')').ok_or_else(|| anyhow!("memory `{t}`"))?;
            let ofs = parse_int(&t[..open]).unwrap_or(0);
            let name = &t[open + 1..close];
            let base = match self.reg(name) {
                Some(Place::G(k)) => k,
                _ => return Err(anyhow!("base `{t}`")),
            };
            let addr = if rv_base(base) {
                vec![]
            } else {
                vec![Place::G(base)]
            };
            return Ok(mem_operand(self.value(name, state), ofs, width, addr));
        }
        if let Some(p) = self.reg(t) {
            if let Place::G(k) = p
                && rv_base(k)
            {
                return Ok(Opnd::None);
            }
            return Ok(Opnd::Reg(p));
        }
        if parse_int(t).is_some() {
            return Ok(Opnd::None);
        }
        // rounding modes (`rtz`) and the like
        Ok(Opnd::None)
    }

    fn effects(
        &self,
        mn: &str,
        ops: &[Opnd],
        raw: &[&str],
        refers: Option<&str>,
        state: &mut ArchState,
    ) -> Result<Effects> {
        let mut e = Effects::default();
        let read_all = |e: &mut Effects, from: usize| {
            for o in &ops[from.min(ops.len())..] {
                o.places_read(&mut e.reads);
            }
        };
        match mn {
            "nop" => {}
            "ret" | "jr" => e.flow = Flow::Ret,
            "j" => match ops.first() {
                Some(Opnd::Target(t)) => e.flow = Flow::Jump(*t),
                _ => return Err(anyhow!("jump target")),
            },
            "jal" => match ops.last() {
                Some(Opnd::Target(t)) => e.flow = Flow::Call(*t),
                _ => return Err(anyhow!("call target")),
            },
            "jalr" => {
                // `jalr ra, 0(t0)`: a call; `jalr zero, 0(ra)`: a return
                let link = raw.first().copied().unwrap_or("");
                let target = raw.get(1).and_then(|r| {
                    let open = r.find('(')?;
                    let close = r.find(')')?;
                    self.reg(&r[open + 1..close])
                });
                if link == "zero" {
                    e.flow = Flow::Ret;
                } else {
                    if let Some(Place::G(k)) = target {
                        if !rv_base(k) {
                            e.reads.push(Place::G(k));
                        }
                        e.flow = Flow::External(state.func_in.get(RV_X[k as usize]).cloned());
                    } else {
                        e.flow = Flow::External(None);
                    }
                }
            }
            "beq" | "bne" | "blt" | "bge" | "bltu" | "bgeu" | "beqz" | "bnez" => {
                read_all(&mut e, 0);
                match ops.last() {
                    Some(Opnd::Target(t)) => e.flow = Flow::Branch(*t),
                    _ => return Err(anyhow!("branch target")),
                }
            }
            "sd" | "fsd" | "sw" | "fsw" => {
                ops[0].places_read(&mut e.reads);
                ops[1].write(&mut e);
            }
            "xor" | "sub"
                if ops.len() == 3 && ops[1] == ops[2] && matches!(&ops[1], Opnd::Reg(_)) =>
            {
                ops[0].write(&mut e)
            }
            _ => {
                if ops.is_empty() {
                    return Err(anyhow!("no rule"));
                }
                read_all(&mut e, 1);
                ops[0].write(&mut e);
            }
        }
        // the values of general registers: addresses and constants
        let rv_value = |r: &str| -> Option<Sym> {
            match parse_int(r) {
                Some(v) => Some(Sym::Const(v)),
                None => self.value(r, state),
            }
        };
        if raw.first().is_some_and(|r| RV_X.contains(r)) {
            e.defines = match (mn, raw.len()) {
                ("add" | "addi", 3) => rv_value(raw[1])
                    .zip(rv_value(raw[2]))
                    .and_then(|(a, b)| a.plus(b)),
                ("lui", 2) => parse_int(raw[1]).map(|v| Sym::Const(v << 12)),
                ("mv", 2) => rv_value(raw[1]),
                _ => None,
            };
        }
        if let Some(r) = raw.first()
            && RV_X.contains(r)
            && !matches!(
                mn,
                "sd" | "sw" | "jalr" | "beq" | "bne" | "blt" | "bge" | "bltu" | "bgeu"
            )
        {
            match refers.and_then(|l| {
                l.strip_prefix("_func_")
                    .or_else(|| l.strip_prefix("_simd_"))
            }) {
                Some(op) if mn == "ld" => {
                    state
                        .func_in
                        .insert(r.to_string(), op.trim_end_matches('_').to_string());
                }
                _ if mn != "auipc" => {
                    state.func_in.remove(*r);
                }
                _ => {}
            }
        }
        Ok(e)
    }

    fn clobbered(&self, place: Place, _slot_bytes: usize) -> bool {
        match place {
            // fs0-fs11 are callee-saved
            Place::F(n) => !matches!(n, 8 | 9 | 18..=27),
            // t0-t6, a0-a7, ra
            Place::G(k) => matches!(k, 1 | 5..=7 | 10..=17 | 28..=31),
            _ => false,
        }
    }

    fn arg(&self, k: usize) -> Place {
        Place::F(10 + k as u8)
    }

    fn int_result(&self) -> Place {
        Place::G(10)
    }

    fn entry_valid(&self) -> Vec<Place> {
        // fs9-fs11 (Gen(27..29)): `pow2i` keeps fs11 (or fs10) in t1 around its use
        vec![Place::F(25), Place::F(26), Place::F(27)]
    }

    fn name(&self, place: Place) -> String {
        match place {
            Place::F(n) => RV_F[n as usize].to_string(),
            Place::G(n) => RV_X[n as usize].to_string(),
            Place::K(n) => format!("k{n}"),
            _ => String::new(),
        }
    }
}

// ---------------------------------------------------------------------------------------------
// the analysis

/// a set of places (dense indices)
#[derive(Clone, PartialEq, Eq, Debug)]
struct Bits(Vec<u64>);

impl Bits {
    fn empty(n: usize) -> Bits {
        Bits(vec![0; n.div_ceil(64)])
    }

    fn full(n: usize) -> Bits {
        let mut b = Bits(vec![!0; n.div_ceil(64)]);
        if n % 64 != 0 {
            let last = b.0.len() - 1;
            b.0[last] = (1u64 << (n % 64)) - 1;
        }
        b
    }

    fn has(&self, k: usize) -> bool {
        self.0[k / 64] >> (k % 64) & 1 != 0
    }

    fn set(&mut self, k: usize) {
        self.0[k / 64] |= 1 << (k % 64);
    }

    fn clear(&mut self, k: usize) {
        self.0[k / 64] &= !(1 << (k % 64));
    }

    fn and(&mut self, o: &Bits) {
        for (a, b) in self.0.iter_mut().zip(&o.0) {
            *a &= b;
        }
    }

    fn or(&mut self, o: &Bits) {
        for (a, b) in self.0.iter_mut().zip(&o.0) {
            *a |= b;
        }
    }

    fn minus(&mut self, o: &Bits) {
        for (a, b) in self.0.iter_mut().zip(&o.0) {
            *a &= !b;
        }
    }

    fn ones(&self) -> impl Iterator<Item = usize> + '_ {
        self.0.iter().enumerate().flat_map(|(w, x)| {
            (0..64)
                .filter(move |b| x >> b & 1 != 0)
                .map(move |b| w * 64 + b)
        })
    }
}

/// an instruction with its effects as dense sets
struct Insn {
    pc: usize,
    text: String,
    reads: Vec<usize>,
    writes: Vec<usize>,
    merges: Vec<usize>,
    flow: Flow,
    /// External: the places read (arguments)
    call_reads: Vec<usize>,
    /// External: the stack places written through the pointers passed (results)
    call_writes: Vec<usize>,
    /// reads memory at an address not followed (`Place::AnyMem`): for liveness, any granule
    reads_any: bool,
    /// reads the constant pool (constant tracking: its memory operand is a constant)
    pool: bool,
    /// reads the parameters (read-only memory that is not constant)
    params: bool,
    /// copies a value (a load, store, move or broadcast): not an operation to fold
    is_move: bool,
    /// writes memory at an address not followed
    writes_any: bool,
}

/// a funclet's summary
#[derive(Clone)]
struct Summary {
    /// read before written on some path from the entry (the reads checked at a call)
    needs: Bits,
    /// `needs` and the memory read through addresses not followed (for liveness)
    needs_live: Bits,
    /// valid at the return when nothing is valid at the entry (written on every path)
    made: Bits,
    /// valid at the return when everything is valid at the entry (not killed on any path)
    keep: Bits,
    /// `made` and `keep` on some path
    made_may: Bits,
    keep_may: Bits,
}

struct Analysis<'a> {
    arch: &'a dyn Arch,
    frame: &'a Frame,
    insns: Vec<Insn>,
    /// pc -> index
    at: HashMap<usize, usize>,
    places: Vec<Place>,
    n: usize,
    body_end: usize,
    /// the call's clobbers and results as sets
    clobber: Bits,
    results: Bits,
    all_mem: Bits,
    /// every granule of `Mem` and of the stack frame (what `Insn::reads_any` may read)
    any_mem: Bits,
    /// backward liveness counts the reads of memory not followed (`Insn::reads_any`) as reads
    /// of all of it: dead stores and clobbers; not for a funclet's `needs` (checked at calls)
    any_live: bool,
    findings: Vec<Finding>,
    reported: HashSet<(usize, usize)>,
    summaries: HashMap<usize, Summary>,
    /// the basic block of each instruction, and each block's instructions [start, end)
    block: Vec<u32>,
    blocks: Vec<(usize, usize)>,
}

/// the successors of an instruction in a region: indices, `None` for the end of the body
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Succ {
    At(usize),
    End,
    Exit,
}

impl<'a> Analysis<'a> {
    fn place_name(&self, k: usize) -> String {
        let p = self.places[k];
        let sb = self.frame.slot_bytes as i64;
        match p {
            Place::Mem(g) => {
                let slot = g * 8 / sb;
                let lane = (g * 8 % sb) / 8;
                if sb > 8 {
                    format!("Mem[{slot}] lane {lane}")
                } else {
                    format!("Mem[{slot}]")
                }
            }
            Place::Stack(g) => {
                let slot = g * 8 / sb;
                let lane = (g * 8 % sb) / 8;
                if sb > 8 {
                    format!("Stack[{slot}] lane {lane}")
                } else {
                    format!("Stack[{slot}]")
                }
            }
            p => self.arch.name(p),
        }
    }

    fn succs(&self, i: usize) -> Vec<Succ> {
        let next = |pc: usize| -> Succ {
            if pc == self.body_end {
                Succ::End
            } else {
                match self.at.get(&pc) {
                    Some(&k) if pc < self.body_end => Succ::At(k),
                    _ => Succ::Exit,
                }
            }
        };
        let fall = if i + 1 < self.insns.len() {
            next(self.insns[i + 1].pc)
        } else {
            Succ::End
        };
        match &self.insns[i].flow {
            Flow::Next | Flow::Call(_) | Flow::External(_) => vec![fall],
            Flow::Jump(t) => vec![next(*t)],
            Flow::Branch(t) => vec![fall, next(*t)],
            Flow::Ret => vec![],
        }
    }

    /// the instructions reachable from `entry` (not through calls), in order
    fn region(&self, entry: usize) -> Vec<usize> {
        let mut seen = vec![false; self.insns.len()];
        let mut stack = vec![entry];
        while let Some(i) = stack.pop() {
            if seen[i] {
                continue;
            }
            seen[i] = true;
            for s in self.succs(i) {
                if let Succ::At(k) = s {
                    stack.push(k);
                }
            }
        }
        (0..self.insns.len()).filter(|i| seen[*i]).collect()
    }

    /// the forward transfer of one instruction (`may`: of the may-valid analysis)
    fn forward(&self, i: usize, s: &mut Bits, may: bool) {
        let ins = &self.insns[i];
        match &ins.flow {
            Flow::Call(t) => {
                if let Some(sum) = self.at.get(t).and_then(|k| self.summaries.get(k)) {
                    if may {
                        s.and(&sum.keep_may);
                        s.or(&sum.made_may);
                    } else {
                        s.and(&sum.keep);
                        s.or(&sum.made);
                    }
                }
            }
            Flow::External(_) => {
                s.minus(&self.clobber);
                s.or(&self.results);
                for &w in &ins.call_writes {
                    s.set(w);
                }
            }
            _ => {}
        }
        for &w in ins.writes.iter().chain(&ins.merges) {
            s.set(w);
        }
    }

    /// the blocks of a region (its instructions, as `region` gives them)
    fn blocks_of(&self, region: &[usize]) -> Vec<usize> {
        let mut out: Vec<usize> = region.iter().map(|&i| self.block[i] as usize).collect();
        out.dedup();
        out.sort_unstable();
        out.dedup();
        out
    }

    /// the successors of a block (those of its last instruction)
    fn block_succs(&self, b: usize) -> Vec<Succ> {
        self.succs(self.blocks[b].1 - 1)
    }

    /// forward valid-place analysis of a region from `entry` (a block's first instruction) with
    /// `init`: the state at the start of each block reached, at the funclet returns and at the
    /// end of the body. A place is valid if it is on every path to the point (`may`: on some)
    fn valid(
        &self,
        entry: usize,
        init: &Bits,
        may: bool,
    ) -> (HashMap<usize, Bits>, Option<Bits>, Option<Bits>) {
        let mut before: HashMap<usize, Bits> = HashMap::new();
        let mut at_ret: Option<Bits> = None;
        let mut at_end: Option<Bits> = None;
        let b0 = self.block[entry] as usize;
        debug_assert_eq!(self.blocks[b0].0, entry);
        before.insert(b0, init.clone());
        let mut work = vec![b0];
        while let Some(b) = work.pop() {
            let mut s = before[&b].clone();
            let (lo, hi) = self.blocks[b];
            for i in lo..hi {
                self.forward(i, &mut s, may);
            }
            if self.insns[hi - 1].flow == Flow::Ret {
                meet(&mut at_ret, &s, may);
            }
            for succ in self.block_succs(b) {
                match succ {
                    Succ::At(k) => {
                        let bk = self.block[k] as usize;
                        let changed = match before.get_mut(&bk) {
                            Some(old) => {
                                let prev = old.clone();
                                if may {
                                    old.or(&s);
                                } else {
                                    old.and(&s);
                                }
                                *old != prev
                            }
                            None => {
                                before.insert(bk, s.clone());
                                true
                            }
                        };
                        if changed {
                            work.push(bk);
                        }
                    }
                    Succ::End => meet(&mut at_end, &s, may),
                    Succ::Exit => {}
                }
            }
        }
        (before, at_ret, at_end)
    }

    /// backward liveness of a region: the live set at the end of each block; `at_end`/`at_ret`
    /// are live at the end of the body and at the funclet returns. Returns (live at the end of
    /// each block, live at `entry`)
    fn live(
        &self,
        region: &[usize],
        entry: usize,
        at_end: &Bits,
        at_ret: &Bits,
    ) -> (HashMap<usize, Bits>, Bits) {
        let blocks = self.blocks_of(region);
        let mut after: HashMap<usize, Bits> = HashMap::new();
        let mut before: HashMap<usize, Bits> = HashMap::new();
        let mut preds: HashMap<usize, Vec<usize>> = HashMap::new();
        for &b in &blocks {
            for s in self.block_succs(b) {
                if let Succ::At(k) = s {
                    preds.entry(self.block[k] as usize).or_default().push(b);
                }
            }
        }
        let mut work: Vec<usize> = blocks.clone();
        let mut queued: HashSet<usize> = blocks.iter().copied().collect();
        while let Some(b) = work.pop() {
            queued.remove(&b);
            let mut out = Bits::empty(self.n);
            for s in self.block_succs(b) {
                match s {
                    Succ::At(k) => {
                        if let Some(x) = before.get(&(self.block[k] as usize)) {
                            out.or(x);
                        }
                    }
                    Succ::End => out.or(at_end),
                    Succ::Exit => {}
                }
            }
            let (lo, hi) = self.blocks[b];
            if self.insns[hi - 1].flow == Flow::Ret {
                out.or(at_ret);
            }
            let mut inn = out.clone();
            for i in (lo..hi).rev() {
                self.backward(i, &mut inn);
            }
            after.insert(b, out);
            if before.get(&b) != Some(&inn) {
                before.insert(b, inn);
                for &p in preds.get(&b).map(|v| v.as_slice()).unwrap_or(&[]) {
                    if queued.insert(p) {
                        work.push(p);
                    }
                }
            }
        }
        let at_entry = before
            .remove(&(self.block[entry] as usize))
            .unwrap_or_else(|| Bits::empty(self.n));
        (after, at_entry)
    }

    /// the live set before instruction `i`, from the live set after it (in place)
    fn backward(&self, i: usize, s: &mut Bits) {
        let ins = &self.insns[i];
        for &w in &ins.writes {
            s.clear(w);
        }
        match &ins.flow {
            Flow::Call(t) => {
                if let Some(sum) = self.at.get(t).and_then(|k| self.summaries.get(k)) {
                    s.minus(&sum.made);
                    s.or(if self.any_live {
                        &sum.needs_live
                    } else {
                        &sum.needs
                    });
                }
            }
            Flow::External(_) => {
                s.minus(&self.results);
                s.minus(&self.clobber);
                for &w in &ins.call_writes {
                    s.clear(w);
                }
                for &r in &ins.call_reads {
                    s.set(r);
                }
            }
            _ => {}
        }
        for &r in ins.reads.iter().chain(&ins.merges) {
            s.set(r);
        }
        if ins.reads_any && self.any_live {
            s.or(&self.any_mem);
        }
    }

    /// The clobber check (`Config::verify`'s labels `@mir:<index>:<registers>`, before the code of
    /// each MIR instruction, `Mir::rerun`): an FP register written in the code of an MIR
    /// instruction (in the body's own code, or by a funclet it calls) that is not among the
    /// instruction's destinations, and is live where its code ends, holds a value something reads
    /// later that the generator has overwritten. Without the labels, nothing is checked.
    fn check_clobbers(
        &mut self,
        labels: &[(usize, String)],
        main: &[usize],
        after: &HashMap<usize, Bits>,
        body_end: usize,
    ) {
        let marks = mir_marks(labels);
        if marks.is_empty() {
            return;
        }
        let in_main: HashSet<usize> = main.iter().copied().collect();
        let saved = self.arch.entry_valid();
        let place_of: HashMap<Place, usize> = self
            .places
            .iter()
            .enumerate()
            .map(|(k, p)| (*p, k))
            .collect();

        // at the instruction that ends a range (the next range's first, live before it):
        // (place, the instruction that wrote it last in the range, the MIR index)
        let mut checks: HashMap<usize, Vec<(usize, usize, usize)>> = HashMap::new();
        for (r, (pc, k, defs)) in marks.iter().enumerate() {
            let Some(defs) = defs else { continue };
            let end = marks.get(r + 1).map(|m| m.0).unwrap_or(body_end);
            if end <= *pc || end >= body_end {
                // empty, or ending at the end of the body (only memory is live there)
                continue;
            }
            let (Some(&lo), Some(&hi)) = (self.at.get(pc), self.at.get(&end)) else {
                continue;
            };
            let allowed: Vec<usize> = defs
                .iter()
                .filter_map(|d| place_of.get(&Place::F(*d)).copied())
                .collect();
            let mut last: HashMap<usize, usize> = HashMap::new();
            for i in lo..hi {
                if !in_main.contains(&i) {
                    continue;
                }
                // whole writes only: a partial write keeps the value's low lanes (scalar kernels)
                let ins = &self.insns[i];
                for &w in &ins.writes {
                    last.insert(w, i);
                }
                if let Flow::Call(t) = ins.flow
                    && let Some(sum) = self.at.get(&t).and_then(|f| self.summaries.get(f))
                {
                    for w in sum.made_may.ones() {
                        last.insert(w, i);
                    }
                }
            }
            for (w, i) in last {
                // the callee-saved registers outside every pool hold the caller's value, never an
                // MIR value (a generator restores one it borrowed)
                if matches!(self.places[w], Place::F(_))
                    && !allowed.contains(&w)
                    && !saved.contains(&self.places[w])
                {
                    checks.entry(hi).or_default().push((w, i, *k));
                }
            }
        }
        if checks.is_empty() {
            return;
        }

        let mut blocks: Vec<usize> = after.keys().copied().collect();
        blocks.sort_unstable();
        for b in blocks {
            let mut s = after[&b].clone();
            let (lo, hi) = self.blocks[b];
            for i in (lo..hi).rev() {
                self.backward(i, &mut s);
                if let Some(list) = checks.get(&i).cloned() {
                    for (w, writer, k) in list {
                        if s.has(w) {
                            let msg = format!(
                                "clobbers {}: the code of MIR instruction {k} writes it, but it is \
                                 not that instruction's destination and its value is read later",
                                self.place_name(w)
                            );
                            self.report(writer, true, msg, w + (2 << 40));
                        }
                    }
                }
            }
        }
    }

    /// dead stores in a region: writes of registers and stack slots not live after them
    /// (`after`: `live`'s sets at the ends of the blocks)
    fn check_dead_stores(&mut self, after: &HashMap<usize, Bits>, labels: &[(usize, String)]) {
        // with the trace labels: the MIR instruction whose code each pc is in
        let marks = mir_marks(labels);
        let mir_of = |pc: usize| -> Option<&(usize, usize, Option<Vec<u8>>)> {
            let k = marks.partition_point(|m| m.0 <= pc);
            if k == 0 {
                None
            } else {
                Some(&marks[k - 1])
            }
        };
        let mut blocks: Vec<usize> = after.keys().copied().collect();
        blocks.sort_unstable();
        for b in blocks {
            let mut s = after[&b].clone();
            let (lo, hi) = self.blocks[b];
            for i in (lo..hi).rev() {
                // dead: nothing the instruction writes is read (a vector store whose lane 0 the
                // code reads from the register instead is not)
                let writes: Vec<usize> = self.insns[i]
                    .writes
                    .iter()
                    .copied()
                    .filter(|w| matches!(self.places[*w], Place::F(_) | Place::Stack(_)))
                    .collect();
                if let Some(&w) = writes.first()
                    && writes.iter().all(|w| !s.has(*w))
                {
                    let name = match self.places[w] {
                        Place::Stack(_) if writes.len() > 1 => {
                            format!("{} ({} granules)", self.place_name(w), writes.len())
                        }
                        _ => self.place_name(w),
                    };
                    // the program's own (an MIR instruction's result, or an MIR `Save`: its value
                    // is never used), or the generator's (an instruction it added)
                    let origin = match (mir_of(self.insns[i].pc), self.places[w]) {
                        (Some((_, k, Some(defs))), Place::F(r)) if defs.contains(&r) => {
                            format!(" (the result of MIR instruction {k})")
                        }
                        (Some((_, k, Some(defs))), Place::Stack(_)) if defs.is_empty() => {
                            format!(" (stored by MIR instruction {k})")
                        }
                        (Some(_), _) => " (generator code)".to_string(),
                        (None, _) => String::new(),
                    };
                    let msg =
                        format!("dead store: {name} is not read before it is overwritten{origin}");
                    self.report(i, false, msg, w + (1 << 40));
                }
                self.backward(i, &mut s);
            }
        }
    }

    fn report(&mut self, i: usize, error: bool, message: String, key: usize) {
        if self.reported.insert((i, key)) {
            let ins = &self.insns[i];
            self.findings.push(Finding {
                pc: ins.pc,
                insn: ins.text.clone(),
                error,
                message,
            });
        }
    }

    /// Calls in funclets, and calls that hand over their return address in a register. On ARM and RISC-V
    /// a call overwrites the link register, so a funclet that calls must save it: on the machine
    /// stack, or for a leaf in x15 or t6, which no call below may use again. A C function is never
    /// called in a funclet: there nothing saves the link register, and on x86-64 the stack is not
    /// aligned (a warning: it works with most functions).
    fn check_return_addresses(&mut self, main: &[usize], funclets: &[usize]) {
        const KEY: usize = usize::MAX - 2;
        #[derive(PartialEq)]
        enum Saved {
            Nowhere,
            Register,
            Stack,
        }
        // x86-64 pushes return addresses
        let links = |s: &Self, i: usize| !s.insns[i].text.starts_with("call");
        let saved = |s: &Self, i: usize| {
            // (a RISC-V call is `auipc t0`, `jalr ra`)
            let before = s.insns[..i].iter().rev().map(|q| q.text.as_str());
            let before = before.skip_while(|t| t.starts_with("auipc")).next();
            let words: Vec<&str> = before.unwrap_or("").split_whitespace().take(3).collect();
            match words[..] {
                ["mov", "x15,", "x30"] | ["add", "t6,", "ra,"] => Saved::Register,
                ["stp", "x30,", ..] | ["sd", "ra,", ..] => Saved::Stack,
                _ => Saved::Nowhere,
            }
        };
        let calls: HashMap<usize, Vec<usize>> = funclets
            .iter()
            .map(|&f| {
                let region = self.region(f).into_iter();
                let is_call =
                    |i: &usize| matches!(self.insns[*i].flow, Flow::Call(_) | Flow::External(_));
                (f, region.filter(is_call).collect())
            })
            .collect();
        let mut found: Vec<(usize, bool, &str)> = Vec::new();
        for &i in calls.values().flatten() {
            let external = matches!(self.insns[i].flow, Flow::External(_));
            if external && !links(self, i) {
                found.push((
                    i,
                    false,
                    "a C function called in a funclet: the stack is not aligned",
                ));
            } else if links(self, i) && saved(self, i) == Saved::Nowhere {
                found.push((
                    i,
                    true,
                    "a call in a funclet loses the funclet's return address",
                ));
            }
        }
        for &i in main.iter().chain(calls.values().flatten()) {
            if let Flow::Call(t) = self.insns[i].flow
                && saved(self, i) == Saved::Register
                && let Some(f) = self.at.get(&t)
                && calls.get(f).is_some_and(|c| !c.is_empty())
            {
                let message = "the return address is kept in a register, but the funclet called is not a leaf";
                found.push((i, true, message));
            }
        }
        found.sort_unstable();
        for (i, error, message) in found {
            self.report(i, error, message.into(), KEY);
        }
    }

    /// the errors of a region: reads of places valid on no path (`before`: the may-valid states
    /// at the starts of the blocks); a place valid on some paths only is read by design in
    /// selects (the branches of an `ifelse` each write their own slot, and the select after them
    /// reads both)
    fn check_reads(&mut self, before: &HashMap<usize, Bits>) {
        let mut blocks: Vec<usize> = before.keys().copied().collect();
        blocks.sort_unstable();
        for b in blocks {
            let mut s = before[&b].clone();
            let (lo, hi) = self.blocks[b];
            for i in lo..hi {
                let reads: Vec<usize> = self.insns[i]
                    .reads
                    .iter()
                    .chain(&self.insns[i].call_reads)
                    .copied()
                    .collect();
                for r in reads {
                    if !s.has(r) {
                        let msg =
                            format!("reads {}, which holds no value here", self.place_name(r));
                        self.report(i, true, msg, r);
                    }
                }
                if let Flow::Call(t) = self.insns[i].flow
                    && let Some(sum) = self.at.get(&t).and_then(|k| self.summaries.get(k)).cloned()
                {
                    for r in sum.needs.ones() {
                        if !s.has(r) {
                            let msg = format!(
                                "the funclet at {t:x} reads {}, which holds no value here",
                                self.place_name(r)
                            );
                            self.report(i, true, msg, r);
                        }
                    }
                }
                self.forward(i, &mut s, true);
            }
        }
    }
}

fn meet(acc: &mut Option<Bits>, s: &Bits, may: bool) {
    match acc {
        Some(a) if may => a.or(s),
        Some(a) => a.and(s),
        None => *acc = Some(s.clone()),
    }
}

/// the instruction's text, with targets as `@<address>` and the label it refers to
fn item_text(item: &Item, names: &BTreeMap<usize, String>) -> (String, Option<String>, String) {
    let mut text = String::new();
    let mut shown = String::new();
    for p in &item.pieces {
        match p {
            Piece::Text(t) => {
                text.push_str(t);
                shown.push_str(t);
            }
            Piece::Target(a) => {
                text.push_str(&format!("@{a}"));
                match names.get(a) {
                    Some(n) => shown.push_str(n),
                    None => shown.push_str(&format!("{a:#x}")),
                }
            }
            Piece::Page { .. } => {
                text.push('0');
                shown.push_str("@page");
            }
            Piece::Lo12 { value, .. } => {
                text.push_str(&value.to_string());
                shown.push_str(&value.to_string());
            }
            Piece::Rel { target, .. } => {
                text.push_str(&format!("+@{target}"));
                match names.get(target) {
                    Some(n) => shown.push_str(&format!("+{n}")),
                    None => shown.push_str(&format!("+{target:#x}")),
                }
            }
        }
    }
    let refers = item.refers.and_then(|r| names.get(&r).cloned());
    (plain(&text).to_string(), refers, plain(&shown).to_string())
}

fn intern(p: Place, index: &mut HashMap<Place, usize>, places: &mut Vec<Place>) -> usize {
    *index.entry(p).or_insert_with(|| {
        places.push(p);
        places.len() - 1
    })
}

fn arch_of(arch: &str) -> Result<Box<dyn Arch>> {
    match arch {
        "x86_64" => Ok(Box::new(X86)),
        "aarch64" => Ok(Box::new(Arm)),
        "riscv64" => Ok(Box::new(Riscv)),
        _ => Err(anyhow!("no verifier for {arch}")),
    }
}

/// Verifies a kernel (`code`: its bytes, `labels`: `MachineCode::labels`) of `arch` ("x86_64",
/// "aarch64", "riscv64"); `kind` names it in the report.
pub fn verify(
    arch: &str,
    kind: &str,
    code: &[u8],
    labels: &[(usize, String)],
    frame: &Frame,
) -> Result<Report> {
    let rules = arch_of(arch)?;
    let label_at = |name: &str| {
        labels
            .iter()
            .find(|(_, n)| n == name)
            .map(|(o, _)| *o)
            .ok_or_else(|| anyhow!("the kernel has no {name} label"))
    };
    let body = label_at("@body")?;
    let body_end = label_at("@body_end")?;
    let code_end = labels
        .iter()
        .find(|(_, n)| n == "@data")
        .map(|(o, _)| *o)
        .unwrap_or(code.len())
        .min(code.len());

    let mut names: BTreeMap<usize, String> = BTreeMap::new();
    for (ofs, name) in labels {
        names.insert(*ofs, name.clone());
    }

    let items = decoder(arch)?.decode(&code[..code_end]);
    let mut state = ArchState::default();
    let mut index: HashMap<Place, usize> = HashMap::new();
    let mut places: Vec<Place> = Vec::new();

    // the inputs and outputs first
    let sb = frame.slot_bytes as i64;
    for slot in frame.outputs.clone().chain(frame.inputs.clone()) {
        for g in granules(Place::Mem, slot as i64 * sb, frame.slot_bytes) {
            intern(g, &mut index, &mut places);
        }
    }
    let args: Vec<usize> = (0..2)
        .map(|k| intern(rules.arg(k), &mut index, &mut places))
        .collect();
    let int_result = intern(rules.int_result(), &mut index, &mut places);

    let mut insns = Vec::new();
    let mut findings = Vec::new();
    let mut read_only = Vec::new();
    for item in &items {
        // straight-line values only
        if names.contains_key(&item.pc) {
            state.sym.clear();
        }
        let (mut text, refers, mut shown) = item_text(item, &names);
        // x86 `.insn` (an encoding `as` has no spelling for): the instruction is in the note
        if text.starts_with(".insn")
            && let Some(note) = &item.note
        {
            text = note.clone();
            shown = format!("{shown}    ({note})");
        }
        for prefix in ["rex.w ", "rex ", "data16 "] {
            if let Some(rest) = text.strip_prefix(prefix) {
                text = rest.to_string();
            }
        }
        // RISC-V `auipc t0, 0` + `jalr zero, N(t0)`: a jump to the address the pair computes
        // (`jalr ra, N(t0)` to code: a call); `jalr zero, 0(ra)` stays a return
        if arch == "riscv64"
            && text.starts_with("jalr")
            && let Some(target) = item.refers.filter(|a| *a < code_end)
        {
            let link = text
                .split_whitespace()
                .nth(1)
                .unwrap_or("")
                .trim_end_matches(',');
            text = if link == "zero" {
                format!("j @{target}")
            } else {
                format!("jal {link}, @{target}")
            };
        }
        // `.word`, `.byte`: not an instruction symjit emits (or padding)
        let t = text.trim();
        let (mn, rest) = t.split_once(' ').unwrap_or((t, ""));
        let raw_ops = split_operands(rest);
        let raw: Vec<&str> = raw_ops.iter().map(|s| s.as_str()).collect();
        let ops = if mn.starts_with('.') {
            Err(anyhow!("not an instruction"))
        } else {
            let width = rules.width(mn, &raw);
            raw.iter()
                .map(|o| rules.operand(o, width, &state))
                .collect::<Result<Vec<_>>>()
        };
        // for the constant tracking: a load from the constant pool (a pool operand, or an
        // operand naming a constant of the data area: RISC-V's `auipc` + load), a read of the
        // parameters (read-only, not constants), a move
        let data_label = refers.as_deref().is_some_and(|l| {
            l.starts_with('_') && !l.starts_with("_func_") && !l.starts_with("_simd_")
        });
        let (mut pool, mut params) = (false, false);
        if let Ok(ops) = &ops {
            for o in ops {
                if let Opnd::Mem {
                    read_only: true,
                    pool: p,
                    ..
                } = o
                {
                    pool |= *p;
                    params |= !*p;
                }
            }
            if data_label && ops.iter().any(|o| matches!(o, Opnd::Mem { .. })) {
                pool = true;
            }
        }
        let is_move = rules.is_move(mn);
        let mut eff =
            ops.and_then(|ops| rules.effects(mn, &ops, &raw, refers.as_deref(), &mut state));
        if let Ok(e) = &mut eff {
            if e.read_only_write {
                read_only.push(item.pc);
            }
        }
        let e = match eff {
            Ok(e) => e,
            Err(err) => {
                if item.pc >= body && item.pc < body_end {
                    findings.push(Finding {
                        pc: item.pc,
                        insn: shown.clone(),
                        error: true,
                        message: format!("no verifier rule: {err}"),
                    });
                }
                Effects::default()
            }
        };
        let mut ix = |v: &[Place]| -> Vec<usize> {
            v.iter()
                .map(|p| intern(*p, &mut index, &mut places))
                .collect()
        };
        let reads_any = e.reads.contains(&Place::AnyMem);
        let e_reads: Vec<Place> = e
            .reads
            .iter()
            .copied()
            .filter(|p| *p != Place::AnyMem)
            .collect();
        let reads = ix(&e_reads);
        let writes = ix(&e.writes);
        let merges = ix(&e.merges);
        let mut e = e;
        if let Flow::Call(t) = e.flow
            && (t < body || t >= body_end)
        {
            // a call of the kernel itself (`@self`, recursion): the kernel convention, as
            // `Frame::calls` records it under `@self`
            e.flow = Flow::External(Some("@self".to_string()));
        }
        let call_reads = match &e.flow {
            Flow::External(Some(op)) => match frame.calls.get(op) {
                Some(Conv::Regs(n)) => args[..(*n).min(2)].to_vec(),
                Some(Conv::Stack(n)) => {
                    let first = (SPILL_AREA as i64) * sb;
                    granules(Place::Stack, first, *n * frame.slot_bytes)
                        .into_iter()
                        .filter(|_| *n > 0)
                        .map(|p| intern(p, &mut index, &mut places))
                        .collect()
                }
                Some(Conv::Complex(_)) => args[..2].to_vec(),
                None => vec![],
            },
            _ => vec![],
        };
        let mut call_reads = call_reads;
        // a called function may write its results (and a kernel-convention callee its
        // `Stack[4]`, `Stack[5]`) through the stack addresses passed to it; a binary complex
        // function reads its second argument there
        let conv = match &e.flow {
            Flow::External(Some(op)) => frame.calls.get(op).copied(),
            _ => None,
        };
        let complex_call = matches!(conv, Some(Conv::Complex(_)));
        let binary_complex = conv == Some(Conv::Complex(2));
        let mut call_writes = Vec::new();
        if let Flow::External(_) = &e.flow {
            for (name, value) in state.sym.drain() {
                if let Sym::Addr(Region::Stack, ofs) = value
                    && rules.is_arg_gpr(&name)
                {
                    // a complex function: one complex number (SIMD kernels call it lane by
                    // lane); a kernel-convention callee: `Stack[4]`, `Stack[5]`
                    let bytes = if complex_call {
                        16
                    } else {
                        2 * frame.slot_bytes
                    };
                    for g in granules(Place::Stack, ofs, bytes) {
                        let k = intern(g, &mut index, &mut places);
                        call_writes.push(k);
                        if binary_complex {
                            call_reads.push(k);
                        }
                    }
                }
            }
        } else if let Some(first) = raw.first() {
            match e.defines {
                Some(v) => {
                    state.sym.insert(first.to_string(), v);
                }
                None if !e.writes.is_empty() || !e.merges.is_empty() => {
                    state.sym.remove(*first);
                }
                None => {}
            }
        }
        insns.push(Insn {
            pc: item.pc,
            text: shown,
            reads,
            writes,
            merges,
            flow: e.flow,
            call_reads,
            call_writes,
            reads_any,
            pool,
            params,
            is_move,
            writes_any: e.writes_any,
        });
    }

    let n = places.len();
    let at: HashMap<usize, usize> = insns.iter().enumerate().map(|(k, i)| (i.pc, k)).collect();
    let mut clobber = Bits::empty(n);
    let mut results = Bits::empty(n);
    let mut all_mem = Bits::empty(n);
    let mut any_mem = Bits::empty(n);
    for (k, p) in places.iter().enumerate() {
        if rules.clobbered(*p, frame.slot_bytes) {
            clobber.set(k);
        }
        if matches!(p, Place::Mem(_)) {
            all_mem.set(k);
        }
        if matches!(p, Place::Mem(_) | Place::Stack(_)) {
            any_mem.set(k);
        }
    }
    for &a in &args {
        results.set(a);
    }
    results.set(int_result);

    let mut an = Analysis {
        arch: rules.as_ref(),
        frame,
        insns,
        at,
        places,
        n,
        body_end,
        clobber,
        results,
        all_mem,
        any_mem,
        any_live: true,
        findings,
        reported: HashSet::new(),
        summaries: HashMap::new(),
        block: Vec::new(),
        blocks: Vec::new(),
    };
    for pc in read_only {
        let i = an.at[&pc];
        if pc >= body && pc < body_end {
            an.report(
                i,
                true,
                "writes to read-only memory (parameters or constants)".into(),
                usize::MAX,
            );
        }
    }

    let entry = *an
        .at
        .get(&body)
        .ok_or_else(|| anyhow!("@body is not at an instruction"))?;

    // basic blocks: they start at the entry, at the targets of jumps, branches and calls, after
    // jumps, branches and returns, and at the end of the body
    let count = an.insns.len();
    let mut leader = vec![false; count + 1];
    leader[0] = true;
    leader[entry] = true;
    leader[count] = true;
    if let Some(&k) = an.at.get(&body_end) {
        leader[k] = true;
    }
    for (i, ins) in an.insns.iter().enumerate() {
        match ins.flow {
            Flow::Jump(t) | Flow::Branch(t) | Flow::Call(t) => {
                if let Some(&k) = an.at.get(&t) {
                    leader[k] = true;
                }
            }
            _ => {}
        }
        if matches!(ins.flow, Flow::Jump(_) | Flow::Branch(_) | Flow::Ret) {
            leader[i + 1] = true;
        }
    }
    let mut start = 0;
    for i in 1..=count {
        if leader[i] {
            an.blocks.push((start, i));
            start = i;
        }
    }
    an.block = vec![0; count];
    for (b, &(lo, hi)) in an.blocks.iter().enumerate() {
        for k in lo..hi {
            an.block[k] = b as u32;
        }
    }

    // the funclets: the targets of calls reachable from the body, innermost first
    let main = an.region(entry);
    let mut funclets: Vec<usize> = Vec::new();
    let mut todo: Vec<usize> = main.clone();
    let mut seen: HashSet<usize> = HashSet::new();
    while let Some(i) = todo.pop() {
        if let Flow::Call(t) = an.insns[i].flow
            && let Some(&k) = an.at.get(&t)
            && seen.insert(k)
        {
            funclets.push(k);
            todo.extend(an.region(k));
        }
    }
    an.check_return_addresses(&main, &funclets);
    let mut analyzed = main.len();
    // innermost first: a funclet's callees are found after it
    for &f in funclets.iter().rev() {
        let region = an.region(f);
        analyzed += region.len();
        let full = Bits::full(n);
        let none = Bits::empty(n);
        let (_, keep, _) = an.valid(f, &full, false);
        let (_, made, _) = an.valid(f, &none, false);
        let (before_top, keep_may, _) = an.valid(f, &full, true);
        let (_, made_may, _) = an.valid(f, &none, true);
        an.any_live = false;
        let (_, needs) = an.live(&region, f, &none, &none);
        an.any_live = true;
        let (_, needs_live) = an.live(&region, f, &none, &none);
        an.check_reads(&before_top);
        an.summaries.insert(
            f,
            Summary {
                needs,
                needs_live,
                made: made.unwrap_or_else(|| Bits::full(n)),
                keep: keep.unwrap_or_else(|| Bits::full(n)),
                made_may: made_may.unwrap_or_else(|| Bits::full(n)),
                keep_may: keep_may.unwrap_or_else(|| Bits::full(n)),
            },
        );
    }

    // the body
    let mut init = Bits::empty(n);
    for p in an.arch.entry_valid() {
        if let Some(&k) = index.get(&p) {
            init.set(k);
        }
    }
    for slot in frame.inputs.clone() {
        for g in granules(Place::Mem, slot as i64 * sb, frame.slot_bytes) {
            init.set(an.index_of(g, &index));
        }
    }
    let (_, _, at_end) = an.valid(entry, &init, false);
    let (before, _, _) = an.valid(entry, &init, true);
    an.check_reads(&before);
    drop(before);
    if at_end.is_none() && !frame.outputs.is_empty() {
        let last = *main.last().unwrap_or(&entry);
        an.report(
            last,
            true,
            "no path reaches the end of the body".into(),
            usize::MAX - 1,
        );
    }
    if let Some(end) = &at_end {
        for slot in frame.outputs.clone() {
            for g in granules(Place::Mem, slot as i64 * sb, frame.slot_bytes) {
                let k = index[&g];
                if !end.has(k) {
                    let msg = format!("the output {} is not written", an.place_name(k));
                    let last = *main.last().unwrap_or(&entry);
                    an.report(last, true, msg, k);
                }
            }
        }
    }

    // dead stores: registers and stack slots written and not read
    // live at the end: memory, and the callee-saved registers the caller gets back
    let mut at_end_live = an.all_mem.clone();
    for p in an.arch.entry_valid() {
        if let Some(&k) = index.get(&p) {
            at_end_live.set(k);
        }
    }
    let (after, _) = an.live(&main, entry, &at_end_live, &Bits::full(n));
    an.check_dead_stores(&after, labels);

    // clobbers: with `verify`'s trace labels, a register written in an MIR instruction's code
    // that is not one of its destinations must not be live at the end of that code
    an.check_clobbers(labels, &main, &after, body_end);

    // constant tracking (notes)
    let constants = an.check_constants(entry, labels);

    let mut findings = an.findings;
    findings.sort_by_key(|f| (f.pc, !f.error));
    Ok(Report {
        arch: arch.to_string(),
        kernel: kind.to_string(),
        instructions: analyzed,
        findings,
        constants,
        clobber_check: labels.iter().any(|(_, n)| n.starts_with("@mir:")),
    })
}

impl Analysis<'_> {
    /// constant tracking: the transfer of one instruction on the constants (`s[place]`: the
    /// instruction that defined the constant the place holds, `NOT_CONST` if none); returns
    /// whether the instruction's inputs are all constants
    fn const_forward(&self, i: usize, s: &mut [u32]) -> bool {
        let ins = &self.insns[i];
        let def = i as u32;
        let clear = |s: &mut [u32], set: &Bits| {
            for k in set.ones() {
                s[k] = NOT_CONST;
            }
        };
        match &ins.flow {
            Flow::Call(t) => {
                // a funclet: what it may write is no longer known
                match self.at.get(t).and_then(|k| self.summaries.get(k)) {
                    Some(sum) => {
                        for (k, v) in s.iter_mut().enumerate() {
                            if !sum.keep.has(k) {
                                *v = NOT_CONST;
                            }
                        }
                    }
                    None => s.fill(NOT_CONST),
                }
                false
            }
            Flow::External(op) => {
                // a math function (register or complex convention) of constants; the kernel
                // convention (`__Arg` slots: applets, recursion) may read the parameters and
                // write memory, and internal functions (`_yield_`) are not math
                let conv = op.as_deref().and_then(|o| self.frame.calls.get(o)).copied();
                let pure = matches!(conv, Some(Conv::Regs(_) | Conv::Complex(_)))
                    && !op.as_deref().is_some_and(|o| o.starts_with('_'));
                let c = pure
                    && !ins.call_reads.is_empty()
                    && ins.call_reads.iter().all(|r| s[*r] != NOT_CONST);
                clear(s, &self.clobber);
                if !pure {
                    clear(s, &self.any_mem);
                }
                for &w in ins.writes.iter().chain(&ins.merges).chain(&ins.call_writes) {
                    s[w] = NOT_CONST;
                }
                if c {
                    let parts = if matches!(conv, Some(Conv::Complex(_))) {
                        2
                    } else {
                        1
                    };
                    for k in 0..parts {
                        let a = self.arch.arg(k);
                        if let Some(x) = self.places.iter().position(|p| *p == a) {
                            s[x] = def;
                        }
                    }
                    for &w in &ins.call_writes {
                        s[w] = def;
                    }
                }
                c
            }
            _ => {
                if ins.writes_any {
                    clear(s, &self.any_mem);
                }
                // a pool load through an address not followed (RISC-V `auipc` + `fld`) reads
                // only the pool
                let c = (!ins.reads_any || ins.pool)
                    && !ins.params
                    && ins.reads.iter().all(|r| s[*r] != NOT_CONST);
                // a partial write: constant if the rest was (a new value, defined here)
                for &m in &ins.merges {
                    s[m] = if c && s[m] != NOT_CONST {
                        def
                    } else {
                        NOT_CONST
                    };
                }
                for &w in &ins.writes {
                    s[w] = if c { def } else { NOT_CONST };
                }
                c
            }
        }
    }

    /// constant tracking over the body: a place holds a constant at a point if, on every path
    /// to it, its value comes from the same instruction, whose inputs were constants (so a value
    /// carried around a loop, such as a counter, is not a constant); the notes are the
    /// instructions that compute a constant from constants
    fn check_constants(&self, entry: usize, labels: &[(usize, String)]) -> Vec<Finding> {
        let b0 = self.block[entry] as usize;
        let mut before: HashMap<usize, Vec<u32>> = HashMap::new();
        before.insert(b0, vec![NOT_CONST; self.n]);
        let mut work = vec![b0];
        while let Some(b) = work.pop() {
            let mut s = before[&b].clone();
            let (lo, hi) = self.blocks[b];
            for i in lo..hi {
                self.const_forward(i, &mut s);
            }
            for succ in self.block_succs(b) {
                if let Succ::At(k) = succ {
                    let bk = self.block[k] as usize;
                    let changed = match before.get_mut(&bk) {
                        Some(old) => {
                            let mut changed = false;
                            for (o, v) in old.iter_mut().zip(&s) {
                                if *o != *v && *o != NOT_CONST {
                                    *o = NOT_CONST;
                                    changed = true;
                                }
                            }
                            changed
                        }
                        None => {
                            before.insert(bk, s.clone());
                            true
                        }
                    };
                    if changed {
                        work.push(bk);
                    }
                }
            }
        }
        let marks = mir_marks(labels);
        let mut out = Vec::new();
        let mut blocks: Vec<usize> = before.keys().copied().collect();
        blocks.sort_unstable();
        for b in blocks {
            let mut s = before[&b].clone();
            let (lo, hi) = self.blocks[b];
            for i in lo..hi {
                let c = self.const_forward(i, &mut s);
                let ins = &self.insns[i];
                let message = match &ins.flow {
                    Flow::External(Some(op)) if c => format!("calls {op} with constant arguments"),
                    Flow::Next | Flow::Branch(_)
                        if c && !ins.is_move
                            && (ins.pool || !ins.reads.is_empty())
                            && ins
                                .writes
                                .iter()
                                .chain(&ins.merges)
                                .any(|w| matches!(self.places[*w], Place::F(_))) =>
                    {
                        "computes a constant from constants".to_string()
                    }
                    _ => continue,
                };
                let k = marks.partition_point(|m| m.0 <= ins.pc);
                let origin = if k > 0 {
                    format!(" (MIR instruction {})", marks[k - 1].1)
                } else {
                    String::new()
                };
                out.push(Finding {
                    pc: ins.pc,
                    insn: ins.text.clone(),
                    error: false,
                    message: format!("{message}{origin}"),
                });
            }
        }
        out.sort_by_key(|f| f.pc);
        out
    }

    fn index_of(&self, p: Place, index: &HashMap<Place, usize>) -> usize {
        index[&p]
    }
}

#[cfg(test)]
mod tests {
    use super::parse_int;

    #[test]
    fn integers() {
        assert_eq!(parse_int("42"), Some(42));
        assert_eq!(parse_int("-0x10"), Some(-16));
        assert_eq!(parse_int("+0x7fffffffffffffff"), Some(i64::MAX));
        // a 64-bit pattern with the top bit set (`movabs`)
        assert_eq!(
            parse_int("0x80b6802c7d48561c"),
            Some(0x80b6802c7d48561cu64 as i64)
        );
        assert_eq!(parse_int("0x1ffffffffffffffff"), None);
        assert_eq!(parse_int("rcx"), None);
    }
}
