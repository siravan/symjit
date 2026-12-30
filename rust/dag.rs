//! The `dag` register allocator: an optional pass (`Config::dag`) for small straight-line programs,
//! such as pacrunner's fragments. It ports pacrunner's hand compiler (`handgen.py`):
//!
//!   - the program becomes a DAG of values: the inputs (`Mem`/`Param` locations read before any
//!     write), the constants, and the operations, shared when equal (commutative operands in a
//!     canonical order); stack slots and registers are only names of values here;
//!   - `IfElse` and `Select` are one operation, of the condition's value (`Kind::Select`): the
//!     schedule computes a mask next to its use, in a register;
//!   - negations folded where IEEE gives the same bits: a + (-b) = a - b, (-a)·b = -(a·b),
//!     --a = a, ... (`Dag::bi`);
//!   - with `fastmath`, sums and differences take a product nothing else reads as a fused operation
//!     (`Program::fuse`), wherever the product is computed: the peephole optimizer, which runs
//!     before, sees only neighbouring instructions;
//!   - the schedule: post-order from the outputs (the `Mem` locations written), in the order they
//!     are first written, each value once, the argument that needs more registers first (Ershov
//!     numbers; handgen takes them in order); values no output needs are dropped;
//!   - registers allocated over the pool by next use (Belady): when the pool runs out, the
//!     resident value used furthest ahead is evicted, inputs and constants first (they are
//!     reloaded from where they came from, never spilled); a computed value is spilled to a stack
//!     slot (from the first one after the argument area: the program's own stack temporaries are
//!     all values of the DAG now; `allocate` returns the frame the code needs); an input or constant read only once may stay a memory
//!     operand (`LoadMath`, `LoadConstMath`);
//!   - an output is stored as soon as its value is computed, and its register freed (handgen
//!     stores them all at the end); only an output to a location that is also read as an input
//!     (or whose value is an input or a constant) is stored at the end, after every input is
//!     read.
//!
//! Then the bridge's coalescing (`crate::coalesce`) runs on the result. A program the pass cannot
//! take goes to the bridge allocator (`BridgeAllocator`) instead: compress mode, complex programs,
//! calls, labels and branches, registers other than `Gen`, `Ret` and `Temp`, a stack
//! slot read before it is written or in the argument area. There is no size limit: building the
//! DAG is linear, and scheduling and allocation work on the DAG, which is no larger than the
//! program (much smaller when the program repeats subexpressions, e.g. compiled without CSE).

use std::collections::HashMap;

use anyhow::{anyhow, Result};

use super::bridge::{BridgeAllocator, Pool};
use super::config::Config;
use super::mir::{ArithOp, BinOp, FusedOp, Instruction, Mir, UniOp};
use super::serializer::MirWriter;
use super::symbol::Loc;
use super::utils::Reg;

/// `promote`'s register pass over `mir` for the kernels of `pool`: the `dag` allocator if the
/// option is set and it takes the program, the bridge allocator otherwise. Returns the stack
/// slots the code needs (0: no more than before), which the caller's frame must hold (the
/// compactor recomputes it; without it, the stack size must be raised to it). `fresh`: a program
/// being compiled, whose products may be fused (`Program::fuse`), as the peephole optimizer does
/// (from `opt_level` 1); not a loaded one, or a copy of the shared MIR, which keep their operations.
pub fn allocate(config: &Config, pool: Pool, mir: &mut Mir, fresh: bool) -> Result<usize> {
    if config.dag() {
        let mut dag = DagAllocator::new(config, pool);
        dag.fuses = fresh && config.fastmath() && config.opt_level() >= 1;
        if let Some(need) = dag.optimize(mir) {
            return Ok(need);
        }
    }
    BridgeAllocator::with_pool(config.clone(), pool).optimize(mir)?;
    Ok(0)
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum Kind {
    In(Loc),
    Const(u32),
    Uni(u8),
    Bi(u8),
    Fused(u8),
    Select, // condition, true value, false value
}

#[derive(Clone, Debug)]
struct Node {
    kind: Kind,
    args: [usize; 3],
    n: usize, // the number of arguments
}

impl Node {
    fn args(&self) -> &[usize] {
        &self.args[..self.n]
    }

    fn is_leaf(&self) -> bool {
        matches!(self.kind, Kind::In(_) | Kind::Const(_))
    }
}

#[derive(Default)]
struct Dag {
    nodes: Vec<Node>,
    index: HashMap<(Kind, [usize; 3]), usize>,
}

impl Dag {
    fn mk(&mut self, kind: Kind, args: &[usize]) -> usize {
        let mut a = [usize::MAX; 3];
        a[..args.len()].copy_from_slice(args);
        // exact in IEEE arithmetic: a + b = b + a, a·b = b·a
        let commutative =
            matches!(kind, Kind::Bi(op) if op == BinOp::Plus as u8 || op == BinOp::Times as u8);
        if commutative && a[1] < a[0] {
            a.swap(0, 1);
        }
        if let Some(&k) = self.index.get(&(kind, a)) {
            return k;
        }
        let k = self.nodes.len();
        self.nodes.push(Node {
            kind,
            args: a,
            n: args.len(),
        });
        self.index.insert((kind, a), k);
        k
    }
}

/// A value of the program: a node and a sign (negated if true), so that negations fold into
/// the operations that are exact under them (handgen's `Dag.conv`)
type Val = (usize, bool);

impl Dag {
    /// `v` as a node (an explicit negation if needed)
    fn pos(&mut self, v: Val) -> usize {
        if v.1 {
            self.mk(Kind::Uni(UniOp::Neg as u8), &[v.0])
        } else {
            v.0
        }
    }

    fn uni(&mut self, op: UniOp, a: Val) -> Val {
        match op {
            UniOp::Neg => (a.0, !a.1),
            UniOp::Abs => (self.mk(Kind::Uni(op as u8), &[a.0]), false),
            _ => {
                let a = self.pos(a);
                (self.mk(Kind::Uni(op as u8), &[a]), false)
            }
        }
    }

    /// IEEE arithmetic is exact under negation: (-a)·b = -(a·b), a/(-b) = -(a/b),
    /// a + (-b) = a - b, a - (-b) = a + b, (-a) - (-b) = b - a; only -(a + b) is not -a - b
    /// (at a = -b, a signed zero): (-a) + (-b) and (-a) - b become (-a) - b with an explicit
    /// negation
    fn bi(&mut self, op: BinOp, a: Val, b: Val) -> Val {
        let mk = |d: &mut Dag, op: BinOp, x: usize, y: usize| d.mk(Kind::Bi(op as u8), &[x, y]);
        match op {
            BinOp::Times | BinOp::Divide => (mk(self, op, a.0, b.0), a.1 != b.1),
            BinOp::Plus | BinOp::Minus => {
                // a ± b as a + (±b)
                let b = (b.0, b.1 != (op == BinOp::Minus));
                match (a.1, b.1) {
                    (false, false) => (mk(self, BinOp::Plus, a.0, b.0), false),
                    (false, true) => (mk(self, BinOp::Minus, a.0, b.0), false),
                    (true, false) => (mk(self, BinOp::Minus, b.0, a.0), false),
                    (true, true) => {
                        let na = self.pos(a);
                        (mk(self, BinOp::Minus, na, b.0), false)
                    }
                }
            }
            _ => {
                let (x, y) = (self.pos(a), self.pos(b));
                (mk(self, op, x, y), false)
            }
        }
    }

    /// The bits of `t` or `f`, so negating both is exact: c ? -a : -b = -(c ? a : b)
    fn select(&mut self, c: Val, t: Val, f: Val) -> Val {
        if t == f {
            return t;
        }
        let c = self.pos(c);
        let (t, f, neg) = if t.1 && f.1 {
            (t.0, f.0, true)
        } else {
            (self.pos(t), self.pos(f), false)
        };
        (self.mk(Kind::Select, &[c, t, f]), neg)
    }
}

// indexed by the operation's discriminant (`Kind::Uni(op as u8)`): in the order of `UniOp`
const UNI: [UniOp; 23] = [
    UniOp::Neg,
    UniOp::Not,
    UniOp::Abs,
    UniOp::Root,
    UniOp::RealRoot,
    UniOp::Recip,
    UniOp::Round,
    UniOp::Floor,
    UniOp::Ceiling,
    UniOp::Trunc,
    UniOp::Real,
    UniOp::Imaginary,
    UniOp::Conjugate,
    UniOp::Half,
    UniOp::IsZero,
    UniOp::IsNotZero,
    UniOp::Sign,
    UniOp::Abs2,
    UniOp::TimesI,
    UniOp::TimesNegI,
    UniOp::Pow2i,
    UniOp::GetExp,
    UniOp::GetMant,
];

const BI: [BinOp; 17] = [
    BinOp::Plus,
    BinOp::Minus,
    BinOp::Times,
    BinOp::Divide,
    BinOp::GreaterThan,
    BinOp::GreaterThanEqual,
    BinOp::LittleThan,
    BinOp::LittleThanEqual,
    BinOp::Equal,
    BinOp::NotEqual,
    BinOp::And,
    BinOp::AndNot,
    BinOp::Or,
    BinOp::Xor,
    BinOp::Complex,
    BinOp::Min,
    BinOp::Max,
];

const FUSED: [FusedOp; 4] = [
    FusedOp::MulAdd,
    FusedOp::MulSub,
    FusedOp::NegMulAdd,
    FusedOp::NegMulSub,
];

pub fn arith(op: ArithOp) -> BinOp {
    match op {
        ArithOp::Plus => BinOp::Plus,
        ArithOp::Minus => BinOp::Minus,
        ArithOp::Times => BinOp::Times,
        ArithOp::Divide => BinOp::Divide,
    }
}

/// The memory-operand form of a binary operation (as handgen: not a division)
fn mem_op(op: u8) -> Option<ArithOp> {
    match BI[op as usize] {
        BinOp::Plus => Some(ArithOp::Plus),
        BinOp::Minus => Some(ArithOp::Minus),
        BinOp::Times => Some(ArithOp::Times),
        _ => None,
    }
}

pub struct DagAllocator {
    taken: bool, // a program of a configuration the pass takes (real, not compressed)
    fuses: bool, // `Program::fuse`: set by `allocate`
    fixed: u32,
    pool: Vec<u8>,
    spares_factors: bool, // `Alloc::spares_factors`
}

/// The program as a DAG: the nodes and the outputs (location, value)
struct Program {
    dag: Dag,
    outs: Vec<(Loc, usize)>,
    end: bool,
}

impl Program {
    /// Fuses each a·b + c, a·b - c and c - a·b whose product (or its negation) nothing else reads;
    /// of two such products the second, as the peephole optimizer does. The sum's node becomes the
    /// fused one in place (a product's factors come before it), and the schedule drops the product.
    fn fuse(&mut self) {
        let nodes = &mut self.dag.nodes;
        // how many values and outputs read each value; 0 if no output needs it
        let mut reads = vec![0u32; nodes.len()];
        for (_, v) in self.outs.iter() {
            reads[*v] += 1;
        }
        for k in (0..nodes.len()).rev() {
            if reads[k] > 0 {
                for &c in nodes[k].args() {
                    reads[c] += 1;
                }
            }
        }
        // the factors of a product, and whether it is negated
        let product = |nodes: &[Node], mut k: usize| {
            let neg = nodes[k].kind == Kind::Uni(UniOp::Neg as u8);
            if neg && reads[k] == 1 {
                k = nodes[k].args[0];
            }
            (nodes[k].kind == Kind::Bi(BinOp::Times as u8) && reads[k] == 1)
                .then(|| (nodes[k].args[0], nodes[k].args[1], neg))
        };
        for k in 0..nodes.len() {
            let minus = nodes[k].kind == Kind::Bi(BinOp::Minus as u8);
            if reads[k] == 0 || !(minus || nodes[k].kind == Kind::Bi(BinOp::Plus as u8)) {
                continue;
            }
            let [x, y, _] = nodes[k].args;
            let (op, a, b, c) = if let Some((a, b, neg)) = product(nodes, y) {
                let op = if neg == minus {
                    FusedOp::MulAdd
                } else {
                    FusedOp::NegMulAdd
                };
                (op, a, b, x)
            } else if let Some((a, b, neg)) = product(nodes, x) {
                let op = match (neg, minus) {
                    (false, false) => FusedOp::MulAdd,
                    (false, true) => FusedOp::MulSub,
                    (true, false) => FusedOp::NegMulAdd,
                    (true, true) => FusedOp::NegMulSub,
                };
                (op, a, b, y)
            } else {
                continue;
            };
            nodes[k] = Node {
                kind: Kind::Fused(op as u8),
                args: [a, b, c],
                n: 3,
            };
        }
    }
}

impl DagAllocator {
    pub fn new(config: &Config, pool: Pool) -> DagAllocator {
        let mask = BridgeAllocator::with_pool(config.clone(), pool).registers(false);
        DagAllocator {
            taken: !config.compress() && !config.is_complex(),
            fuses: false,
            fixed: config.fixed(),
            pool: (0..32u8).filter(|r| mask & (1 << r) != 0).collect(),
            // only the MIR of AArch64's own kernels: x86-64 is better off overwriting a factor, and
            // the portable MIR is the same on every target
            spares_factors: pool == Pool::Wide && config.is_arm64(),
        }
    }

    /// For the bodies of funclets called from kernels with the registers of `pool` (`fragment`): all of
    /// them, because the kernels keep nothing in registers across a call. A complexified kernel has
    /// a real one's, not the pairs that its own values are limited to (`BridgeAllocator::registers`).
    pub fn for_funclets(config: &Config, pool: Pool) -> DagAllocator {
        let mut real = config.clone();
        real.set_complex(false);
        DagAllocator::new(&real, pool)
    }

    /// What `fragment`'s code depends on: the registers, as a mask, and `spares_factors`
    pub fn registers(&self) -> (u32, bool) {
        let mask = self.pool.iter().fold(0, |m, r| m | (1 << r));
        (mask, self.spares_factors)
    }

    /// A fragment (straight-line real code, such as an inlined math function) as the body of a
    /// funclet. `code` reads its `args` arguments from `Mem(0..args)` and saves its `results`
    /// to `Mem(args..args + results)`; the funclet has both in `Ret` and `Temp` (at most two each).
    /// The arguments move to `Gen` registers first and the results out last, because the generators
    /// use `Ret` (`Temp` in complex kernels) as scratch for constant operands (`LoadConstMath`).
    /// It uses no memory: an error if `code` does not fit the registers. Without the final `.ret`.
    ///
    /// The fragments are real and have no calls, so they are taken whatever the program's
    /// configuration (`taken`).
    pub fn fragment(
        &self,
        code: &[Instruction],
        args: u32,
        results: u32,
    ) -> Result<Vec<Instruction>> {
        const SCRATCH: [Reg; 2] = [Reg::Ret, Reg::Temp];
        if args > 2 || results > 2 {
            return Err(anyhow!(
                "a fragment has at most two arguments and two results"
            ));
        }
        let prog = self
            .build(code)
            .ok_or_else(|| anyhow!("the fragment is not straight-line code"))?;
        for i in 0..results {
            if !prog.outs.iter().any(|(loc, _)| *loc == Loc::Mem(args + i)) {
                return Err(anyhow!("the fragment does not save its result {i}"));
            }
        }
        if prog.outs.len() != results as usize {
            return Err(anyhow!("the fragment saves more than its results"));
        }
        for node in prog.dag.nodes.iter() {
            if let Kind::In(loc) = node.kind
                && !matches!(loc, Loc::Mem(k) if k < args)
            {
                return Err(anyhow!("the fragment reads {loc:?}, not an argument"));
            }
        }

        let nodes = &prog.dag.nodes;
        let roots: Vec<usize> = prog.outs.iter().map(|(_, v)| *v).collect();
        let sched = schedule(nodes, &roots, &ershov(nodes));
        let order = program_order(&sched);
        let mut best: Option<Vec<Instruction>> = None;
        for sched in [sched, order] {
            let late = vec![false; roots.len()];
            let uses = uses(nodes, &sched, &roots, &late);
            let mut a = Alloc::new(nodes, &uses, self.pool.clone(), self.fixed);
            a.spares_factors = self.spares_factors;
            a.holds_inputs = true;
            let done = a.fragment(&prog.outs, &sched, args, &SCRATCH);
            if done.is_some() && best.as_ref().is_none_or(|b| a.code.len() < b.len()) {
                best = Some(a.code);
            }
        }
        best.ok_or_else(|| anyhow!("the fragment does not fit {} registers", self.pool.len()))
    }

    /// Rewrites `mir` and returns the stack slots it needs (0 without spills); None (and `mir`
    /// as it was) if the pass cannot take it
    pub fn optimize(&mut self, mir: &mut Mir) -> Option<usize> {
        if !self.taken || mir.code.is_complexified || self.pool.len() < 4 {
            return None;
        }
        let code: Vec<Instruction> = mir.code.iter().collect();
        let mut prog = self.build(&code)?;
        if self.fuses {
            prog.fuse();
        }
        let (code, slots) = self.compile(&prog)?;
        let mut code = crate::coalesce::coalesce(code, false);
        if prog.end {
            code.push(Instruction::End);
        }
        let mut l = MirWriter::new();
        for q in code.iter() {
            l.push(q);
        }
        mir.code = l;
        mir.populate_labels();
        Some(if slots > 0 {
            (self.fixed + slots) as usize
        } else {
            0
        })
    }

    /// The DAG of straight-line `code`; None if the pass cannot take it
    fn build(&self, code: &[Instruction]) -> Option<Program> {
        let mut t = Tracer::new(self.fixed);
        let mut end = false;
        for q in code.iter() {
            if end {
                // an instruction after `End`
                return None;
            }
            match q {
                Instruction::Nop => {}
                Instruction::End => end = true,
                Instruction::Save { src, loc } => t.save(src, loc)?,
                _ => {
                    let (dst, v) = t.value(q)?;
                    t.regs.insert(gen_of(dst)?, v);
                }
            }
        }
        Some(t.finish(end))
    }

    /// The schedule and register allocation of `prog` (handgen's `compile_trees`): the code and
    /// the number of spill slots (`Stack[fixed ..]`). Two schedules are allocated, the
    /// Sethi-Ullman post-order and the program's own order, and the shorter code is kept (the
    /// post-order on a tie). The post-order is best for trees and tree-like programs; on DAGs
    /// whose values are read far apart (a program rewriting a few variables many times) it
    /// keeps shared values live longer than the program's order does, and spills where the
    /// program's order does not.
    fn compile(&self, prog: &Program) -> Option<(Vec<Instruction>, u32)> {
        let nodes = &prog.dag.nodes;
        let roots: Vec<usize> = prog.outs.iter().map(|(_, v)| *v).collect();
        let need = ershov(nodes);
        let sched = schedule(nodes, &roots, &need);
        let post = self.allocate(prog, &sched)?;
        let order = program_order(&sched);
        if order == sched {
            return Some(post);
        }
        let own = self.allocate(prog, &order)?;
        Some(if own.0.len() < post.0.len() {
            own
        } else {
            post
        })
    }

    /// The register allocation of `prog` in the order `sched` (a topological order of the
    /// operations the outputs need): the code and the number of spill slots
    fn allocate(&self, prog: &Program, sched: &[usize]) -> Option<(Vec<Instruction>, u32)> {
        let nodes = &prog.dag.nodes;
        let roots: Vec<usize> = prog.outs.iter().map(|(_, v)| *v).collect();
        let at_once = stored_at_once(nodes, &prog.outs);
        let uses = uses(nodes, sched, &roots, &at_once);

        // the outputs stored as soon as their value is computed, by value
        let mut stores: HashMap<usize, Vec<Loc>> = HashMap::new();
        for ((loc, v), now) in prog.outs.iter().zip(at_once.iter()) {
            if *now {
                stores.entry(*v).or_default().push(*loc);
            }
        }

        let mut a = Alloc::new(nodes, &uses, self.pool.clone(), self.fixed);
        a.spares_factors = self.spares_factors;
        for (p, &k) in sched.iter().enumerate() {
            let rd = a.emit_node(k, p)?;
            if let Some(locs) = stores.get(&k) {
                a.store(rd, locs);
                // an output nothing else reads
                a.release(k, p);
            }
        }
        a.store_late_outputs(&prog.outs, &at_once, sched.len())?;
        Some((a.code, a.count))
    }
}

/// The Ershov numbers of the DAG's nodes (the registers a node needs, its arguments evaluated
/// the one needing the most first; 1 for a leaf). The nodes come after their arguments.
fn ershov(nodes: &[Node]) -> Vec<u32> {
    let mut need = vec![1u32; nodes.len()];
    for k in 0..nodes.len() {
        let mut a: Vec<u32> = nodes[k].args().iter().map(|&c| need[c]).collect();
        a.sort_by(|x, y| y.cmp(x));
        need[k] = a
            .iter()
            .enumerate()
            .map(|(i, &x)| x + i as u32)
            .max()
            .unwrap_or(1);
    }
    need
}

/// The arguments of `node` in the order they are evaluated (Sethi-Ullman): the one needing the
/// most registers first, ties in argument order
fn operand_order(node: &Node, need: &[u32]) -> Vec<usize> {
    let mut a: Vec<usize> = node.args().to_vec();
    a.sort_by(|x, y| need[*y].cmp(&need[*x]));
    a
}

/// The schedule: the operations (not the leaves) in post-order from `roots`, in their order, each
/// once, the arguments of each in `operand_order`; nodes no root needs are left out. A topological
/// order: every operation comes after the operations it reads.
fn schedule(nodes: &[Node], roots: &[usize], need: &[u32]) -> Vec<usize> {
    let mut sched: Vec<usize> = Vec::new();
    let mut seen = vec![false; nodes.len()];
    for &r in roots.iter() {
        // (node, the next argument to visit)
        let mut stack = vec![(r, 0usize)];
        while let Some((k, i)) = stack.pop() {
            if i == 0 {
                if seen[k] || nodes[k].is_leaf() {
                    continue;
                }
                seen[k] = true;
            }
            if i < nodes[k].n {
                stack.push((k, i + 1));
                stack.push((operand_order(&nodes[k], need)[i], 0));
            } else {
                sched.push(k);
            }
        }
    }
    sched
}

/// The operations of `sched` in the program's order: by node index, a topological order too (a
/// node comes after its arguments, and `build` numbers them as the program computes them)
fn program_order(sched: &[usize]) -> Vec<usize> {
    let mut order = sched.to_vec();
    order.sort_unstable();
    order
}

/// Per output: whether it is stored as soon as its value is computed. Not if an input is read
/// from its location (then it is stored at the end, after every input is read: the input may be
/// reloaded), nor if its value is an input or a constant.
fn stored_at_once(nodes: &[Node], outs: &[(Loc, usize)]) -> Vec<bool> {
    let read: Vec<Loc> = nodes
        .iter()
        .filter_map(|n| match n.kind {
            Kind::In(loc) => Some(loc),
            _ => None,
        })
        .collect();
    outs.iter()
        .map(|(loc, v)| !read.contains(loc) && !nodes[*v].is_leaf())
        .collect()
}

/// Per value: the schedule positions that read it, ascending; an output stored at the end
/// (`at_once` false) is read at `sched.len()`
fn uses(nodes: &[Node], sched: &[usize], roots: &[usize], at_once: &[bool]) -> Vec<Vec<usize>> {
    let end = sched.len();
    let mut uses: Vec<Vec<usize>> = vec![Vec::new(); nodes.len()];
    for (p, &k) in sched.iter().enumerate() {
        for &c in nodes[k].args() {
            uses[c].push(p);
        }
    }
    for (&r, now) in roots.iter().zip(at_once.iter()) {
        if !now {
            uses[r].push(end);
        }
    }
    uses
}

/// A register's name: `Gen` below 254 (a fragment of the math library has a register for each
/// value), and `Ret`, `Temp` (the scratch registers, only names in code without calls)
fn gen_of(r: &Reg) -> Option<u8> {
    match r {
        Reg::Gen(r) if *r < 254 => Some(*r),
        Reg::Ret => Some(254),
        Reg::Temp => Some(255),
        _ => None,
    }
}

/// `build`'s state: the DAG so far, and the value each register and location holds
struct Tracer {
    dag: Dag,
    regs: HashMap<u8, Val>,
    locs: HashMap<Loc, Val>,
    outs: Vec<Loc>, // the `Mem` locations written, in the order they are first written
    fixed: u32,     // the first stack slot the program may use
}

impl Tracer {
    fn new(fixed: u32) -> Tracer {
        Tracer {
            dag: Dag::default(),
            regs: HashMap::new(),
            locs: HashMap::new(),
            outs: Vec::new(),
            fixed,
        }
    }

    fn read(&self, r: &Reg) -> Option<Val> {
        self.regs.get(&gen_of(r)?).copied()
    }

    /// the value at `loc`: the last one saved there, or an input (None for a stack slot read
    /// before it is written: set outside this code)
    fn load(&mut self, loc: &Loc) -> Option<Val> {
        if let Some(&v) = self.locs.get(loc) {
            return Some(v);
        }
        match loc {
            Loc::Mem(_) | Loc::Param(_) => Some((self.dag.mk(Kind::In(*loc), &[]), false)),
            Loc::Stack(_) => None,
        }
    }

    /// `loc := src`; refused for a parameter, or a stack slot in the argument area
    fn save(&mut self, src: &Reg, loc: &Loc) -> Option<()> {
        let v = self.read(src)?;
        match loc {
            Loc::Stack(idx) if *idx < self.fixed => return None,
            Loc::Stack(_) => {}
            Loc::Mem(_) => {
                if !self.outs.contains(loc) {
                    self.outs.push(*loc);
                }
            }
            Loc::Param(_) => return None,
        }
        self.locs.insert(*loc, v);
        Some(())
    }

    /// the destination of an instruction that writes a register, and the value it writes; None
    /// for an instruction the pass does not take
    fn value<'q>(&mut self, q: &'q Instruction) -> Option<(&'q Reg, Val)> {
        Some(match q {
            Instruction::Load { dst, loc } => (dst, self.load(loc)?),
            Instruction::Mov { dst, s1 } => (dst, self.read(s1)?),
            Instruction::LoadConst { dst, idx } => {
                (dst, (self.dag.mk(Kind::Const(*idx), &[]), false))
            }
            Instruction::Uni { op, dst, s1 } => {
                let a = self.read(s1)?;
                (dst, self.dag.uni(*op, a))
            }
            Instruction::Bi { op, dst, s1, s2 } => {
                let (a, b) = (self.read(s1)?, self.read(s2)?);
                (dst, self.dag.bi(*op, a, b))
            }
            Instruction::Fused { op, dst, a, b, c } => {
                let (a, b, c) = (self.read(a)?, self.read(b)?, self.read(c)?);
                let (a, b, c) = (self.dag.pos(a), self.dag.pos(b), self.dag.pos(c));
                (
                    dst,
                    (self.dag.mk(Kind::Fused(*op as u8), &[a, b, c]), false),
                )
            }
            Instruction::LoadMath { op, dst, s1, loc } => {
                let a = self.read(s1)?;
                let b = self.load(loc)?;
                (dst, self.dag.bi(arith(*op), a, b))
            }
            Instruction::LoadConstMath { op, dst, s1, idx } => {
                let a = self.read(s1)?;
                let b = (self.dag.mk(Kind::Const(*idx), &[]), false);
                (dst, self.dag.bi(arith(*op), a, b))
            }
            Instruction::Select {
                dst,
                cond,
                true_val,
                false_val,
            } => {
                let c = self.read(cond)?;
                let (t, f) = (self.read(true_val)?, self.read(false_val)?);
                (dst, self.dag.select(c, t, f))
            }
            Instruction::IfElse {
                dst,
                true_val,
                false_val,
                cond,
            } => {
                let c = self.load(cond)?;
                let (t, f) = (self.read(true_val)?, self.read(false_val)?);
                (dst, self.dag.select(c, t, f))
            }
            _ => return None,
        })
    }

    /// the program: the DAG and each output's value
    fn finish(mut self, end: bool) -> Program {
        let outs = self
            .outs
            .iter()
            .map(|loc| (*loc, self.dag.pos(self.locs[loc])))
            .collect();
        Program {
            dag: self.dag,
            outs,
            end,
        }
    }
}

/// The allocation state (handgen's closures)
struct Alloc<'a> {
    nodes: &'a [Node],
    uses: &'a [Vec<usize>],
    code: Vec<Instruction>,
    reg: HashMap<usize, u8>,      // value -> register
    free: Vec<u8>,                // free registers, the next one first
    spilled: HashMap<usize, u32>, // computed value -> stack slot
    slots: Vec<u32>,              // freed stack slots (popped from the end)
    base: u32,                    // the first spill slot
    count: u32,                   // the spill slots used
    /// A fused operation goes to its addend's register if the addend is not read again, and else
    /// to a register of none of its operands, if one is free. NEON's `fmla` overwrites the addend:
    /// a result in a factor's register takes two more moves (x86-64 has a form for each).
    spares_factors: bool,
    /// a fragment: its inputs are in registers only, and cannot be reloaded
    holds_inputs: bool,
}

impl<'a> Alloc<'a> {
    fn new(nodes: &'a [Node], uses: &'a [Vec<usize>], pool: Vec<u8>, base: u32) -> Alloc<'a> {
        Alloc {
            nodes,
            uses,
            code: Vec::new(),
            reg: HashMap::new(),
            free: pool,
            spilled: HashMap::new(),
            slots: Vec::new(),
            base,
            count: 0,
            spares_factors: false,
            holds_inputs: false,
        }
    }

    /// The body of a funclet (`DagAllocator::fragment`), or None if it needs memory
    fn fragment(
        &mut self,
        outs: &[(Loc, usize)],
        sched: &[usize],
        args: u32,
        scratch: &[Reg; 2],
    ) -> Option<()> {
        for (k, node) in self.nodes.iter().enumerate() {
            // (an argument the results do not need stays where it is)
            if let Kind::In(Loc::Mem(i)) = node.kind
                && !self.uses[k].is_empty()
            {
                let r = self.alloc(0, &[])?;
                self.code.push(Instruction::Mov {
                    dst: Reg::Gen(r),
                    s1: scratch[i as usize],
                });
                self.reg.insert(k, r);
            }
        }
        for (p, &k) in sched.iter().enumerate() {
            self.emit_node(k, p)?;
        }
        let values: Vec<usize> = outs.iter().map(|(_, v)| *v).collect();
        for &v in values.iter() {
            self.fetch(v, sched.len(), &values)?;
        }
        for (loc, v) in outs.iter() {
            let Loc::Mem(i) = loc else { return None };
            self.code.push(Instruction::Mov {
                dst: scratch[(*i - args) as usize],
                s1: Reg::Gen(*self.reg.get(v)?),
            });
        }
        (self.count == 0).then_some(())
    }

    /// whether `k` can be dropped from its register and loaded again
    fn reloads(&self, k: usize) -> bool {
        match self.nodes[k].kind {
            Kind::In(_) => !self.holds_inputs,
            Kind::Const(_) => true,
            _ => false,
        }
    }

    /// The operation `k` at schedule position `p`: its arguments fetched, the registers of those
    /// not read again freed, the result in a register (returned, and resident)
    fn emit_node(&mut self, k: usize, p: usize) -> Option<u8> {
        let nodes = self.nodes;
        let node = &nodes[k];
        let rd = match node.kind {
            Kind::Bi(op) => self.emit_bi(op, node.args[0], node.args[1], p, node.args())?,
            Kind::Uni(op) => self.emit_uni(op, node.args[0], p)?,
            Kind::Fused(_) | Kind::Select => self.emit_ternary(node.kind, node.args, p)?,
            Kind::In(_) | Kind::Const(_) => return None,
        };
        self.reg.insert(k, rd);
        Some(rd)
    }

    /// Whether `v` can be a memory operand at its use: an input or constant read only there and
    /// not in a register
    fn single_use_leaf(&self, v: usize) -> bool {
        self.nodes[v].is_leaf() && !self.reg.contains_key(&v) && self.uses[v].len() == 1
    }

    /// `x op y`: with `y` as a memory operand (`LoadMath`, `LoadConstMath`) if it is a single-use
    /// leaf, or `x` (the operands swapped, but not for a subtraction)
    fn emit_bi(&mut self, op: u8, x: usize, y: usize, p: usize, keep: &[usize]) -> Option<u8> {
        let (mut x, mut y) = (x, y);
        let mut mem = None;
        if let Some(aop) = mem_op(op) {
            if self.single_use_leaf(y) {
                mem = Some(aop);
            } else if op != BinOp::Minus as u8 && self.single_use_leaf(x) && x != y {
                (x, y) = (y, x);
                mem = Some(aop);
            }
        }
        let rx = self.fetch(x, p, keep)?;
        let ry = if mem.is_none() {
            Some(self.fetch(y, p, keep)?)
        } else {
            None
        };
        self.release(x, p);
        if mem.is_none() {
            self.release(y, p);
        }
        let rd = self.alloc(p, keep)?;
        let (dst, s1) = (Reg::Gen(rd), Reg::Gen(rx));
        self.code.push(match (mem, self.nodes[y].kind) {
            (Some(op), Kind::In(loc)) => Instruction::LoadMath { op, dst, s1, loc },
            (Some(op), Kind::Const(idx)) => Instruction::LoadConstMath { op, dst, s1, idx },
            _ => Instruction::Bi {
                op: BI[op as usize],
                dst,
                s1,
                s2: Reg::Gen(ry?),
            },
        });
        Some(rd)
    }

    fn emit_uni(&mut self, op: u8, x: usize, p: usize) -> Option<u8> {
        let rx = self.fetch(x, p, &[x])?;
        self.release(x, p);
        let rd = self.alloc(p, &[x])?;
        self.code.push(Instruction::Uni {
            op: UNI[op as usize],
            dst: Reg::Gen(rd),
            s1: Reg::Gen(rx),
        });
        Some(rd)
    }

    /// a fused operation or a select. The arguments are released in order, so a value of a select
    /// that dies here gives its register to the result (the last one first), which saves the
    /// generators a move
    fn emit_ternary(&mut self, kind: Kind, args: [usize; 3], p: usize) -> Option<u8> {
        let mut r = [0u8; 3];
        for i in 0..3 {
            r[i] = self.fetch(args[i], p, &args)?;
        }
        for &v in args.iter() {
            self.release(v, p);
        }
        let spared = if self.spares_factors && matches!(kind, Kind::Fused(_)) {
            let free = &self.free;
            free.iter()
                .position(|f| *f == r[2])
                .or_else(|| free.iter().position(|f| !r.contains(f)))
        } else {
            None
        };
        let rd = match spared {
            Some(i) => self.free.remove(i),
            None => self.alloc(p, &args)?,
        };
        let dst = Reg::Gen(rd);
        let [a, b, c] = r.map(Reg::Gen);
        self.code.push(match kind {
            Kind::Fused(op) => Instruction::Fused {
                op: FUSED[op as usize],
                dst,
                a,
                b,
                c,
            },
            Kind::Select => Instruction::Select {
                dst,
                cond: a,
                true_val: b,
                false_val: c,
            },
            _ => return None,
        });
        Some(rd)
    }

    /// stores register `r` to each of `locs`
    fn store(&mut self, r: u8, locs: &[Loc]) {
        for loc in locs.iter() {
            self.code.push(Instruction::Save {
                src: Reg::Gen(r),
                loc: *loc,
            });
        }
    }

    /// The outputs not stored at once (`at_once` false), after the schedule (position `end`). An
    /// output that is an input read from a location another output overwrites is fetched before
    /// any store; the inputs fetched early stay, another output's value may be spilled (or, an
    /// input, reloaded: its location is not written).
    fn store_late_outputs(
        &mut self,
        outs: &[(Loc, usize)],
        at_once: &[bool],
        end: usize,
    ) -> Option<()> {
        let written: Vec<Loc> = outs.iter().map(|(loc, _)| *loc).collect();
        let early: Vec<usize> = outs
            .iter()
            .map(|(_, v)| *v)
            .filter(|&v| matches!(self.nodes[v].kind, Kind::In(loc) if written.contains(&loc)))
            .collect();
        for &v in early.iter() {
            self.fetch(v, end, &early)?;
        }
        for ((loc, v), now) in outs.iter().zip(at_once.iter()) {
            if !now {
                let r = self.fetch(*v, end, &early)?;
                self.store(r, &[*loc]);
            }
        }
        Some(())
    }

    fn next_use(&self, k: usize, p: usize) -> Option<usize> {
        let u = &self.uses[k];
        let i = u.partition_point(|&q| q < p);
        u.get(i).copied()
    }

    /// frees a register: the resident value used furthest ahead (inputs and constants first: no
    /// store); a computed value still needed is spilled
    fn evict(&mut self, p: usize, keep: &[usize]) -> Option<u8> {
        let mut best: Option<((bool, bool, usize), usize)> = None;
        // in register order, for a deterministic choice
        let mut resident: Vec<(usize, u8)> = self.reg.iter().map(|(k, r)| (*k, *r)).collect();
        resident.sort_by_key(|(_, r)| *r);
        for (k, _) in resident {
            if keep.contains(&k) {
                continue;
            }
            let q = self.next_use(k, p);
            let score = (q.is_none(), self.reloads(k), q.unwrap_or(0));
            if best.is_none_or(|(b, _)| score > b) {
                best = Some((score, k));
            }
        }
        let k = best?.1;
        let r = self.reg.remove(&k)?;
        if !self.reloads(k) && self.next_use(k, p).is_some() && !self.spilled.contains_key(&k) {
            let slot = self.slots.pop().unwrap_or_else(|| {
                self.count += 1;
                self.base + self.count - 1
            });
            self.spilled.insert(k, slot);
            self.code.push(Instruction::Save {
                src: Reg::Gen(r),
                loc: Loc::Stack(slot),
            });
        }
        Some(r)
    }

    fn alloc(&mut self, p: usize, keep: &[usize]) -> Option<u8> {
        if self.free.is_empty() {
            self.evict(p, keep)
        } else {
            Some(self.free.remove(0))
        }
    }

    /// `k` in a register (loaded or reloaded)
    fn fetch(&mut self, k: usize, p: usize, keep: &[usize]) -> Option<u8> {
        if let Some(&r) = self.reg.get(&k) {
            return Some(r);
        }
        let r = self.alloc(p, keep)?;
        let dst = Reg::Gen(r);
        self.code.push(match self.nodes[k].kind {
            Kind::In(loc) => Instruction::Load { dst, loc },
            Kind::Const(idx) => Instruction::LoadConst { dst, idx },
            _ => Instruction::Load {
                dst,
                loc: Loc::Stack(*self.spilled.get(&k)?),
            },
        });
        self.reg.insert(k, r);
        Some(r)
    }

    /// after the reads at `p`: frees the register (and the stack slot) of a value not read again
    fn release(&mut self, k: usize, p: usize) {
        if self.next_use(k, p + 1).is_none() {
            if let Some(r) = self.reg.remove(&k) {
                self.free.insert(0, r);
            }
            if let Some(slot) = self.spilled.remove(&k) {
                self.slots.push(slot);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// the tables map discriminants back to operations (`Kind::Uni(op as u8)`, ...): an
    /// operation missing or out of order would turn into another one
    #[test]
    fn op_tables_follow_the_enums() {
        for (i, op) in UNI.iter().enumerate() {
            assert_eq!(*op as usize, i, "UNI[{i}] = {op:?}");
        }
        for (i, op) in BI.iter().enumerate() {
            assert_eq!(*op as usize, i, "BI[{i}] = {op:?}");
        }
        for (i, op) in FUSED.iter().enumerate() {
            assert_eq!(*op as usize, i, "FUSED[{i}] = {op:?}");
        }
        assert_eq!(
            UNI.len(),
            UniOp::GetMant as usize + 1,
            "UNI ends with the last UniOp"
        );
    }

    const MEM: u32 = 8;
    const FIXED: u32 = 20;

    struct Rng(u64);

    impl Rng {
        fn below(&mut self, n: u64) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0 % n
        }
    }

    // ---- the helpers of `compile`, on DAGs built by hand ----

    fn input(d: &mut Dag, i: u32) -> usize {
        d.mk(Kind::In(Loc::Mem(i)), &[])
    }

    fn op(d: &mut Dag, op: BinOp, x: usize, y: usize) -> usize {
        d.mk(Kind::Bi(op as u8), &[x, y])
    }

    /// (a + b)·(c + d): leaves a..d (0..3), s = a + b (4), t = c + d (5), m = s·t (6)
    fn balanced() -> Dag {
        let mut d = Dag::default();
        let l: Vec<usize> = (0..4).map(|i| input(&mut d, i)).collect();
        let s = op(&mut d, BinOp::Plus, l[0], l[1]);
        let t = op(&mut d, BinOp::Plus, l[2], l[3]);
        op(&mut d, BinOp::Times, s, t);
        d
    }

    #[test]
    fn ershov_numbers() {
        assert_eq!(ershov(&balanced().nodes), vec![1, 1, 1, 1, 2, 2, 3]);

        // a chain ((a + b) - c)·d needs 2 registers everywhere; a lone leaf 1
        let mut d = Dag::default();
        let l: Vec<usize> = (0..4).map(|i| input(&mut d, i)).collect();
        let s = op(&mut d, BinOp::Plus, l[0], l[1]);
        let t = op(&mut d, BinOp::Minus, s, l[2]);
        op(&mut d, BinOp::Times, t, l[3]);
        assert_eq!(ershov(&d.nodes), vec![1, 1, 1, 1, 2, 2, 2]);
        assert_eq!(ershov(&[]), Vec::<u32>::new());

        // a fused node: its three arguments, the heaviest first
        let mut d = balanced();
        let c = input(&mut d, 7);
        d.mk(Kind::Fused(0), &[4, 5, c]);
        // 2, 2 + 1, 1 + 2
        assert_eq!(ershov(&d.nodes)[8], 3);
    }

    #[test]
    fn operand_order_heaviest_first() {
        // a - (b·c): the product first; a tie keeps the arguments' order
        let mut d = Dag::default();
        let (a, b, c) = (input(&mut d, 0), input(&mut d, 1), input(&mut d, 2));
        let p = op(&mut d, BinOp::Times, b, c);
        let m = op(&mut d, BinOp::Minus, a, p);
        let need = ershov(&d.nodes);
        assert_eq!(operand_order(&d.nodes[m], &need), vec![p, a]);
        assert_eq!(operand_order(&d.nodes[p], &need), vec![b, c]);
    }

    /// every operation once, after the operations it reads, no leaves
    fn check_schedule(nodes: &[Node], sched: &[usize]) {
        let mut at = vec![usize::MAX; nodes.len()];
        for (p, &k) in sched.iter().enumerate() {
            assert!(!nodes[k].is_leaf());
            assert_eq!(at[k], usize::MAX, "node {k} twice");
            at[k] = p;
        }
        for &k in sched.iter() {
            for &c in nodes[k].args() {
                assert!(nodes[c].is_leaf() || at[c] < at[k], "{c} after {k}");
            }
        }
    }

    #[test]
    fn schedule_post_order() {
        let d = balanced();
        let need = ershov(&d.nodes);
        let sched = schedule(&d.nodes, &[6], &need);
        assert_eq!(sched, vec![4, 5, 6]);
        check_schedule(&d.nodes, &sched);

        // a - (b·c): the heavier second argument first
        let mut d = Dag::default();
        let (a, b, c) = (input(&mut d, 0), input(&mut d, 1), input(&mut d, 2));
        let p = op(&mut d, BinOp::Times, b, c);
        let m = op(&mut d, BinOp::Minus, a, p);
        let need = ershov(&d.nodes);
        assert_eq!(schedule(&d.nodes, &[m], &need), vec![p, m]);
    }

    #[test]
    fn schedule_shares_and_drops() {
        // two outputs sharing s = a + b; u = a·b is needed by no output; an output may be a leaf
        let mut d = Dag::default();
        let (a, b, c) = (input(&mut d, 0), input(&mut d, 1), input(&mut d, 2));
        let s = op(&mut d, BinOp::Plus, a, b);
        let u = op(&mut d, BinOp::Times, a, b);
        let x = op(&mut d, BinOp::Times, s, c);
        let y = op(&mut d, BinOp::Minus, s, c);
        let need = ershov(&d.nodes);
        let sched = schedule(&d.nodes, &[x, y, c, x], &need);
        assert_eq!(sched, vec![s, x, y]);
        assert!(!sched.contains(&u));
        check_schedule(&d.nodes, &sched);
    }

    #[test]
    fn schedule_random_dags() {
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
        for _ in 0..200 {
            let mut d = Dag::default();
            for i in 0..4 {
                input(&mut d, i);
            }
            for _ in 0..30 {
                let n = d.nodes.len() as u64;
                let (x, y) = (rng.below(n) as usize, rng.below(n) as usize);
                let o = [BinOp::Plus, BinOp::Minus, BinOp::Times][rng.below(3) as usize];
                op(&mut d, o, x, y);
            }
            let n = d.nodes.len() as u64;
            let roots: Vec<usize> = (0..3).map(|_| rng.below(n) as usize).collect();
            let need = ershov(&d.nodes);
            let sched = schedule(&d.nodes, &roots, &need);
            check_schedule(&d.nodes, &sched);
            let order = program_order(&sched);
            check_schedule(&d.nodes, &order);
            assert!(order.windows(2).all(|w| w[0] < w[1]));
            // exactly the operations the roots reach
            let mut reach = vec![false; d.nodes.len()];
            let mut todo = roots.clone();
            while let Some(k) = todo.pop() {
                if !reach[k] {
                    reach[k] = true;
                    todo.extend_from_slice(d.nodes[k].args());
                }
            }
            let mut want: Vec<usize> = (0..d.nodes.len())
                .filter(|&k| reach[k] && !d.nodes[k].is_leaf())
                .collect();
            let mut got = sched.clone();
            got.sort();
            want.sort();
            assert_eq!(got, want);
        }
    }

    #[test]
    fn outputs_stored_at_once() {
        // Mem 0..3 inputs, s = (a + b) (4), t = c + d (5)
        let d = balanced();
        let outs = vec![
            (Loc::Mem(8), 4), // a fresh location: at once
            (Loc::Mem(1), 5), // over an input: at the end
            (Loc::Mem(9), 2), // an input's value: at the end
        ];
        assert_eq!(stored_at_once(&d.nodes, &outs), vec![true, false, false]);
    }

    #[test]
    fn uses_by_position() {
        let d = balanced();
        let need = ershov(&d.nodes);
        let sched = schedule(&d.nodes, &[6, 4], &need); // [4, 5, 6]
        let u = uses(&d.nodes, &sched, &[6, 4], &[true, false]);
        assert_eq!(u[0], vec![0]);
        assert_eq!(u[3], vec![1]);
        // s read by m (position 2), and stored at the end (3)
        assert_eq!(u[4], vec![2, 3]);
        assert_eq!(u[6], Vec::<usize>::new());
    }

    /// runs straight-line MIR of the kinds the tests make and the pass writes: the memory after it
    fn eval(code: &[Instruction], mem: &[f64], consts: &[f64]) -> Vec<u64> {
        eval_with(f64::mul_add, code, mem, consts)
    }

    /// `eval` with `fma(a, b, c)` for a·b + c
    fn eval_with(
        fma: fn(f64, f64, f64) -> f64,
        code: &[Instruction],
        mem: &[f64],
        consts: &[f64],
    ) -> Vec<u64> {
        let mut m: HashMap<Loc, f64> = (0..mem.len() as u32)
            .map(|i| (Loc::Mem(i), mem[i as usize]))
            .collect();
        let mut r: HashMap<Reg, f64> = HashMap::new();
        let arith = |op: BinOp, a: f64, b: f64| match op {
            BinOp::Plus => a + b,
            BinOp::Minus => a - b,
            BinOp::Times => a * b,
            BinOp::Divide => a / b,
            BinOp::LittleThan => f64::from_bits(if a < b { !0 } else { 0 }),
            _ => unreachable!(),
        };
        for q in code {
            match q {
                Instruction::Load { dst, loc } => {
                    r.insert(*dst, m[loc]);
                }
                Instruction::Save { src, loc } => {
                    m.insert(*loc, r[src]);
                }
                Instruction::Mov { dst, s1 } => {
                    r.insert(*dst, r[s1]);
                }
                Instruction::LoadConst { dst, idx } => {
                    r.insert(*dst, consts[*idx as usize]);
                }
                Instruction::Uni {
                    op: UniOp::Neg,
                    dst,
                    s1,
                } => {
                    r.insert(*dst, -r[s1]);
                }
                Instruction::Bi { op, dst, s1, s2 } => {
                    r.insert(*dst, arith(*op, r[s1], r[s2]));
                }
                Instruction::LoadMath { op, dst, s1, loc } => {
                    r.insert(*dst, arith(super::arith(*op), r[s1], m[loc]));
                }
                Instruction::LoadConstMath { op, dst, s1, idx } => {
                    r.insert(*dst, arith(super::arith(*op), r[s1], consts[*idx as usize]));
                }
                Instruction::Fused { op, dst, a, b, c } => {
                    let (a, b, c) = (r[a], r[b], r[c]);
                    let v = match op {
                        FusedOp::MulAdd => fma(a, b, c),
                        FusedOp::MulSub => fma(a, b, -c),
                        FusedOp::NegMulAdd => fma(-a, b, c),
                        FusedOp::NegMulSub => fma(-a, b, -c),
                    };
                    r.insert(*dst, v);
                }
                Instruction::Select {
                    dst,
                    cond,
                    true_val,
                    false_val,
                } => {
                    let v = r[if r[cond].to_bits() != 0 {
                        true_val
                    } else {
                        false_val
                    }];
                    r.insert(*dst, v);
                }
                Instruction::IfElse {
                    dst,
                    true_val,
                    false_val,
                    cond,
                } => {
                    let v = r[if m[cond].to_bits() != 0 {
                        true_val
                    } else {
                        false_val
                    }];
                    r.insert(*dst, v);
                }
                Instruction::End | Instruction::Nop => {}
                _ => panic!("{q:?}"),
            }
        }
        (0..mem.len() as u32)
            .map(|i| m[&Loc::Mem(i)].to_bits())
            .collect()
    }

    /// a random straight-line program over registers %0..%5 and `Ret`, inputs and outputs in
    /// `Mem[0..MEM]` (the same locations: outputs overwrite inputs, written ones are read back)
    /// and temporaries in stack slots written before they are read
    fn program(seed: u64, len: usize) -> Vec<Instruction> {
        let mut rng = Rng(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1);
        let regs = [
            Reg::Gen(0),
            Reg::Gen(1),
            Reg::Gen(2),
            Reg::Gen(3),
            Reg::Gen(4),
            Reg::Gen(5),
            Reg::Ret,
        ];
        let mut set: Vec<Reg> = Vec::new(); // registers holding a value
        let mut stack: Vec<u32> = Vec::new(); // written stack slots
        let mut code = Vec::new();
        let ops = [BinOp::Plus, BinOp::Minus, BinOp::Times, BinOp::Divide];
        let aops = [ArithOp::Plus, ArithOp::Minus, ArithOp::Times];
        for _ in 0..len {
            let dst = regs[rng.below(regs.len() as u64) as usize];
            let pick = |rng: &mut Rng, set: &Vec<Reg>| set[rng.below(set.len() as u64) as usize];
            let ins = match rng.below(if set.len() < 2 { 3 } else { 16 }) {
                0 | 1 => Instruction::Load {
                    dst,
                    loc: Loc::Mem(rng.below(MEM as u64) as u32),
                },
                2 => Instruction::LoadConst {
                    dst,
                    idx: rng.below(3) as u32,
                },
                3 if !stack.is_empty() => Instruction::Load {
                    dst,
                    loc: Loc::Stack(stack[rng.below(stack.len() as u64) as usize]),
                },
                3 | 4 => {
                    let k = FIXED + rng.below(4) as u32;
                    if !stack.contains(&k) {
                        stack.push(k);
                    }
                    Instruction::Save {
                        src: pick(&mut rng, &set),
                        loc: Loc::Stack(k),
                    }
                }
                5 => Instruction::Save {
                    src: pick(&mut rng, &set),
                    loc: Loc::Mem(rng.below(MEM as u64) as u32),
                },
                6 => Instruction::Uni {
                    op: UniOp::Neg,
                    dst,
                    s1: pick(&mut rng, &set),
                },
                7 => Instruction::Mov {
                    dst,
                    s1: pick(&mut rng, &set),
                },
                8 => Instruction::LoadMath {
                    op: aops[rng.below(3) as usize],
                    dst,
                    s1: pick(&mut rng, &set),
                    loc: Loc::Mem(rng.below(MEM as u64) as u32),
                },
                9 => Instruction::LoadConstMath {
                    op: aops[rng.below(3) as usize],
                    dst,
                    s1: pick(&mut rng, &set),
                    idx: rng.below(3) as u32,
                },
                14 | 15 => Instruction::Fused {
                    op: FUSED[rng.below(4) as usize],
                    dst,
                    a: pick(&mut rng, &set),
                    b: pick(&mut rng, &set),
                    c: pick(&mut rng, &set),
                },
                12 | 13 => {
                    // a mask, in `Temp` or a stack slot nothing else uses, and its select
                    let (s1, s2) = (pick(&mut rng, &set), pick(&mut rng, &set));
                    let (true_val, false_val) = (pick(&mut rng, &set), pick(&mut rng, &set));
                    let cond = Reg::Temp;
                    code.push(Instruction::Bi {
                        op: BinOp::LittleThan,
                        dst: cond,
                        s1,
                        s2,
                    });
                    if rng.below(2) == 0 {
                        Instruction::Select {
                            dst,
                            cond,
                            true_val,
                            false_val,
                        }
                    } else {
                        let loc = Loc::Stack(FIXED + 9);
                        code.push(Instruction::Save { src: cond, loc });
                        Instruction::IfElse {
                            dst,
                            true_val,
                            false_val,
                            cond: loc,
                        }
                    }
                }
                _ => Instruction::Bi {
                    op: ops[rng.below(4) as usize],
                    dst,
                    s1: pick(&mut rng, &set),
                    s2: pick(&mut rng, &set),
                },
            };
            if let Instruction::Save { .. } = ins {
            } else if !set.contains(&dst) {
                set.push(dst);
            }
            code.push(ins);
        }
        // the last value an output
        if let Some(r) = set.last() {
            code.push(Instruction::Save {
                src: *r,
                loc: Loc::Mem(rng.below(MEM as u64) as u32),
            });
        }
        code.push(Instruction::End);
        code
    }

    fn allocator(pool: usize) -> DagAllocator {
        DagAllocator {
            taken: true,
            fuses: false,
            fixed: FIXED,
            pool: (0..pool as u8).collect(),
            spares_factors: false,
        }
    }

    /// with `spares_factors`, no fused operation takes a factor's register while its addend is still
    /// read (30 registers: one is always free), and the results are the same
    #[test]
    fn fused_operations_spare_their_factors() {
        let consts = [0.5, -1.25, 3.0];
        let (mut moved, mut plain) = (0, 0);
        for seed in 0..400u64 {
            let code = program(seed, 10 + (seed % 60) as usize);
            let mut rng = Rng(seed + 7);
            let mem: Vec<f64> = (0..MEM)
                .map(|_| 0.5 + rng.below(1000) as f64 / 997.0)
                .collect();
            let want = eval(&code, &mem, &consts);
            let on = |code: &[Instruction]| {
                code.iter()
                    .filter(|q| {
                        matches!(q, Instruction::Fused { dst, a, b, c, .. }
                            if dst != c && (dst == a || dst == b))
                    })
                    .count()
            };
            for pool in [4, 5, 8, 14, 30] {
                let mut a = allocator(pool);
                let before = on(&run(&a, &code).0);
                a.spares_factors = true;
                let (got, _) = run(&a, &code);
                assert_eq!(
                    eval(&got, &mem, &consts),
                    want,
                    "seed {seed}, pool {pool}\n{got:?}"
                );
                if pool == 30 {
                    plain += before;
                    moved += on(&got);
                }
            }
        }
        assert!(plain > 0, "no program has the case");
        assert_eq!(moved, 0);
    }

    fn save(src: u8, loc: Loc) -> Instruction {
        Instruction::Save {
            src: Reg::Gen(src),
            loc,
        }
    }

    fn load(dst: u8, loc: Loc) -> Instruction {
        Instruction::Load {
            dst: Reg::Gen(dst),
            loc,
        }
    }

    fn bi(op: BinOp, dst: u8, s1: u8, s2: u8) -> Instruction {
        let [dst, s1, s2] = [dst, s1, s2].map(Reg::Gen);
        Instruction::Bi { op, dst, s1, s2 }
    }

    /// (x, y) -> (x + 0.5 y, x y - x), then n values of x held at once
    fn wide_fragment(n: u8) -> Vec<Instruction> {
        let half = Instruction::LoadConst {
            dst: Reg::Gen(2),
            idx: 0,
        };
        let mut code = vec![
            load(0, Loc::Mem(0)),
            load(1, Loc::Mem(1)),
            half,
            bi(BinOp::Times, 2, 2, 1),
            bi(BinOp::Plus, 2, 0, 2),
            bi(BinOp::Times, 3, 0, 1),
            bi(BinOp::Minus, 3, 3, 0),
        ];
        for i in 0..n {
            code.push(bi(BinOp::Divide, 4 + i, if i == 0 { 1 } else { 3 + i }, 0));
        }
        for i in 0..n {
            code.push(bi(BinOp::Minus, 2, 4 + i, 2));
        }
        code.push(save(2, Loc::Mem(2)));
        code.push(save(3, Loc::Mem(3)));
        code
    }

    /// A fragment's arguments leave `Ret` and `Temp` first, its results enter them last, and nothing
    /// is in memory; the values are the code's
    #[test]
    fn fragments() {
        let consts = [0.5];
        let mem = [1.75, -0.375, 0.0, 0.0];
        for n in [0, 1, 6] {
            let code = wide_fragment(n);
            let want = eval(&code, &mem, &consts);
            for (pool, spares) in [(14, false), (30, false), (27, true)] {
                let mut a = allocator(pool);
                a.spares_factors = spares;
                a.taken = false; // a complex or compressed host program
                let got = a.fragment(&code, 2, 2).unwrap();
                let end = got.len();
                for (i, q) in got.iter().enumerate() {
                    let text = format!("{q:?}");
                    assert!(!text.contains("Mem") && !text.contains("Stack"), "{text}");
                    let scratch = matches!(q, Instruction::Mov { dst, s1 }
                        if !matches!((dst, s1), (Reg::Gen(_), Reg::Gen(_))));
                    assert_eq!(scratch, i < 2 || i >= end - 2, "{i}: {text}\n{got:?}");
                }
                // around it, what the caller does
                let special = |r: Reg, loc| Instruction::Load { dst: r, loc };
                let store = |r: Reg, loc| Instruction::Save { src: r, loc };
                let mut whole = vec![
                    special(Reg::Ret, Loc::Mem(0)),
                    special(Reg::Temp, Loc::Mem(1)),
                ];
                whole.extend(got);
                whole.push(store(Reg::Ret, Loc::Mem(2)));
                whole.push(store(Reg::Temp, Loc::Mem(3)));
                assert_eq!(eval(&whole, &mem, &consts), want, "n = {n}, pool {pool}");
            }
        }
        // refused: too few registers, a location that is no argument, a missing or extra result
        let error = |pool, code: &[Instruction], args, results| {
            allocator(pool)
                .fragment(code, args, results)
                .unwrap_err()
                .to_string()
        };
        let code = wide_fragment(6);
        assert!(error(3, &code, 2, 2).contains("does not fit 3 registers"));
        assert!(error(14, &code, 1, 2).contains("result"));
        let other = [load(0, Loc::Param(0)), save(0, Loc::Mem(1))];
        assert!(error(14, &other, 1, 1).contains("not an argument"));
        let other = [
            load(0, Loc::Mem(0)),
            save(0, Loc::Mem(1)),
            save(0, Loc::Mem(5)),
        ];
        assert!(error(14, &other, 1, 1).contains("more than its results"));
    }

    /// the pass's code for `code` (as `optimize`, without a `Mir`), and its spill slots
    fn run(a: &DagAllocator, code: &[Instruction]) -> (Vec<Instruction>, u32) {
        let mut prog = a.build(code).expect("build");
        if a.fuses {
            prog.fuse();
        }
        let (code, slots) = a
            .compile(&prog)
            .unwrap_or_else(|| panic!("compile {code:?}"));
        let mut code = crate::coalesce::coalesce(code, false);
        code.push(Instruction::End);
        (code, slots)
    }

    /// random programs give the same memory, bit for bit, with a register pool of 4 (spills and
    /// reloads everywhere) to 30
    #[test]
    fn same_memory() {
        let consts = [0.5, -1.25, 3.0];
        for seed in 0..400u64 {
            let code = program(seed, 10 + (seed % 60) as usize);
            let mut rng = Rng(seed + 7);
            let mem: Vec<f64> = (0..MEM)
                .map(|_| 0.5 + rng.below(1000) as f64 / 997.0)
                .collect();
            let want = eval(&code, &mem, &consts);
            for pool in [4, 5, 8, 14, 30] {
                let (got_code, slots) = run(&allocator(pool), &code);
                // spills only above the argument area, within the slots reported
                for q in got_code.iter() {
                    if let Instruction::Save {
                        loc: Loc::Stack(k), ..
                    }
                    | Instruction::Load {
                        loc: Loc::Stack(k), ..
                    } = q
                    {
                        assert!(
                            *k >= FIXED && *k < FIXED + slots,
                            "seed {seed}, pool {pool}: {q:?}"
                        );
                    }
                    if let Instruction::Bi { dst, s1, s2, .. } = q {
                        for r in [dst, s1, s2] {
                            assert!(matches!(r, Reg::Gen(n) if (*n as usize) < pool), "{q:?}");
                        }
                    }
                }
                let got = eval(&got_code, &mem, &consts);
                assert_eq!(
                    got, want,
                    "seed {seed}, pool {pool}\n{code:?}\n{got_code:?}"
                );
            }
        }
    }

    /// a program in the shape of `examples/composer/dag.py`: `n` variables (stack slots, starting
    /// as the inputs `Mem[0..n]`), each row overwriting one with the sum, difference or negation of
    /// others, then the sum of all of them stored in `Mem[0]`
    fn rewrites(seed: u64, n: u32, rows: usize) -> Vec<Instruction> {
        let mut rng = Rng(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1);
        let slot = |i: u32| Loc::Stack(FIXED + i);
        let (r0, r1) = (Reg::Gen(0), Reg::Gen(1));
        let mut code = Vec::new();
        for i in 0..n {
            code.push(Instruction::Load {
                dst: r0,
                loc: Loc::Mem(i),
            });
            code.push(Instruction::Save {
                src: r0,
                loc: slot(i),
            });
        }
        for _ in 0..rows {
            let (d, l, r) = (
                rng.below(n as u64) as u32,
                rng.below(n as u64) as u32,
                rng.below(n as u64) as u32,
            );
            code.push(Instruction::Load {
                dst: r0,
                loc: slot(l),
            });
            match rng.below(5) {
                0 => code.push(Instruction::Uni {
                    op: UniOp::Neg,
                    dst: r0,
                    s1: r0,
                }),
                k => {
                    code.push(Instruction::Load {
                        dst: r1,
                        loc: slot(r),
                    });
                    let op = if k < 3 { BinOp::Plus } else { BinOp::Minus };
                    code.push(Instruction::Bi {
                        op,
                        dst: r0,
                        s1: r0,
                        s2: r1,
                    });
                }
            }
            code.push(Instruction::Save {
                src: r0,
                loc: slot(d),
            });
        }
        code.push(Instruction::Load {
            dst: r0,
            loc: slot(0),
        });
        for i in 1..n {
            code.push(Instruction::Load {
                dst: r1,
                loc: slot(i),
            });
            code.push(Instruction::Bi {
                op: BinOp::Plus,
                dst: r0,
                s1: r0,
                s2: r1,
            });
        }
        code.push(Instruction::Save {
            src: r0,
            loc: Loc::Mem(0),
        });
        code.push(Instruction::End);
        code
    }

    /// the stores to spill slots in `code`
    fn spills(code: &[Instruction]) -> usize {
        code.iter()
            .filter(|q| {
                matches!(
                    q,
                    Instruction::Save {
                        loc: Loc::Stack(_),
                        ..
                    }
                )
            })
            .count()
    }

    /// both orders give the same memory; `compile` keeps the shorter code; with fewer variables
    /// than registers nothing spills (the program's order needs at most one register more than
    /// the variables), though the post-order alone spills on some of these programs
    #[test]
    fn both_orders() {
        let consts = [0.5, -1.25, 3.0];
        let pool = 8;
        let a = allocator(pool);
        let mut post_spilled = 0;
        for seed in 0..100u64 {
            let n = 2 + (seed % (pool as u64 - 2)) as u32; // 2 ..= pool - 1
            let code = rewrites(seed, n, 200);
            let mut rng = Rng(seed + 11);
            let mem: Vec<f64> = (0..MEM)
                .map(|_| 0.5 + rng.below(1000) as f64 / 997.0)
                .collect();
            let want = eval(&code, &mem, &consts);
            let prog = a.build(&code).expect("build");
            let roots: Vec<usize> = prog.outs.iter().map(|(_, v)| *v).collect();
            let sched = schedule(&prog.dag.nodes, &roots, &ershov(&prog.dag.nodes));
            let mut lens = Vec::new();
            for order in [sched.clone(), program_order(&sched)] {
                let (got_code, _) = a.allocate(&prog, &order).expect("allocate");
                lens.push(got_code.len());
                let mut got_code = crate::coalesce::coalesce(got_code, false);
                got_code.push(Instruction::End);
                assert_eq!(eval(&got_code, &mem, &consts), want, "seed {seed}");
            }
            let (post, _) = a.allocate(&prog, &sched).unwrap();
            post_spilled += (spills(&post) > 0) as usize;
            let (best, slots) = a.compile(&prog).unwrap();
            assert_eq!(best.len(), lens[0].min(lens[1]), "seed {seed}");
            if (n as usize) < pool - 1 {
                assert_eq!((spills(&best), slots), (0, 0), "seed {seed}, n {n}");
            }
        }
        assert!(
            post_spilled > 0,
            "the programs do not tell the orders apart"
        );
    }

    /// programs far above the 16384 instructions `dag` once refused (`DAG_MAX`, up to 2.31.0) give
    /// the same memory: 50000 rows of rewrites, and a chain 100000 operations deep (scheduling is
    /// iterative, not recursive)
    #[test]
    fn large_programs() {
        let consts = [0.5, -1.25, 3.0];
        let mut rng = Rng(5);
        let mem: Vec<f64> = (0..MEM)
            .map(|_| 0.5 + rng.below(1000) as f64 / 997.0)
            .collect();
        let code = rewrites(3, MEM, 50_000);
        assert!(code.len() > 50_000);
        let (got, _) = run(&allocator(14), &code);
        assert_eq!(eval(&got, &mem, &consts), eval(&code, &mem, &consts));

        // x <- x * c0 + Mem[1], 100000 times, then stored in Mem[2]
        let mut chain = vec![Instruction::Load {
            dst: Reg::Gen(0),
            loc: Loc::Mem(0),
        }];
        for _ in 0..100_000 {
            chain.push(Instruction::Load {
                dst: Reg::Gen(1),
                loc: Loc::Mem(1),
            });
            chain.push(Instruction::LoadConst {
                dst: Reg::Gen(2),
                idx: 0,
            });
            chain.push(Instruction::Bi {
                op: BinOp::Times,
                dst: Reg::Gen(0),
                s1: Reg::Gen(0),
                s2: Reg::Gen(2),
            });
            chain.push(Instruction::Bi {
                op: BinOp::Plus,
                dst: Reg::Gen(0),
                s1: Reg::Gen(0),
                s2: Reg::Gen(1),
            });
        }
        chain.push(Instruction::Save {
            src: Reg::Gen(0),
            loc: Loc::Mem(2),
        });
        chain.push(Instruction::End);
        let (got, _) = run(&allocator(14), &chain);
        assert_eq!(eval(&got, &mem, &consts), eval(&chain, &mem, &consts));
    }

    /// outputs that overwrite each other's inputs (a swap through memory) are stored after every
    /// input is read
    #[test]
    fn swap() {
        let code = vec![
            Instruction::Load {
                dst: Reg::Gen(0),
                loc: Loc::Mem(0),
            },
            Instruction::Load {
                dst: Reg::Gen(1),
                loc: Loc::Mem(1),
            },
            Instruction::Save {
                src: Reg::Gen(1),
                loc: Loc::Mem(0),
            },
            Instruction::Save {
                src: Reg::Gen(0),
                loc: Loc::Mem(1),
            },
            Instruction::End,
        ];
        for pool in [4, 14] {
            let (got, _) = run(&allocator(pool), &code);
            assert_eq!(
                eval(&got, &[1.0, 2.0], &[]),
                vec![2f64.to_bits(), 1f64.to_bits()],
                "{got:?}"
            );
        }
    }

    /// negations fold: -(-a) is a, (-a)·b + c is c - a·b
    #[test]
    fn negations_fold() {
        let code = vec![
            Instruction::Load {
                dst: Reg::Gen(0),
                loc: Loc::Mem(0),
            },
            Instruction::Uni {
                op: UniOp::Neg,
                dst: Reg::Gen(0),
                s1: Reg::Gen(0),
            },
            Instruction::LoadMath {
                op: ArithOp::Times,
                dst: Reg::Gen(1),
                s1: Reg::Gen(0),
                loc: Loc::Mem(1),
            },
            Instruction::LoadMath {
                op: ArithOp::Plus,
                dst: Reg::Gen(1),
                s1: Reg::Gen(1),
                loc: Loc::Mem(2),
            },
            Instruction::Uni {
                op: UniOp::Neg,
                dst: Reg::Gen(2),
                s1: Reg::Gen(0),
            },
            Instruction::Save {
                src: Reg::Gen(1),
                loc: Loc::Mem(3),
            },
            Instruction::Save {
                src: Reg::Gen(2),
                loc: Loc::Mem(4),
            },
            Instruction::End,
        ];
        let (got, _) = run(&allocator(14), &code);
        assert!(
            !got.iter()
                .any(|q| matches!(q, Instruction::Uni { op: UniOp::Neg, .. })),
            "{got:?}"
        );
        let mem = [1.5, 2.25, -0.75, 0.0, 0.0];
        assert_eq!(eval(&got, &mem, &[]), eval(&code, &mem, &[]));
    }

    fn count(code: &[Instruction], f: fn(&Instruction) -> bool) -> usize {
        code.iter().filter(|q| f(q)).count()
    }

    fn is_fused(q: &Instruction) -> bool {
        matches!(q, Instruction::Fused { .. })
    }

    fn is_times(q: &Instruction) -> bool {
        matches!(
            q,
            Instruction::Bi {
                op: BinOp::Times,
                ..
            } | Instruction::LoadMath {
                op: ArithOp::Times,
                ..
            } | Instruction::LoadConstMath {
                op: ArithOp::Times,
                ..
            }
        )
    }

    /// Fusing changes only the rounding: with a·b rounded before the sum, the fused programs give the
    /// same memory, bit for bit. A second run finds nothing more to fuse.
    #[test]
    fn fusing() {
        let consts = [0.5, -1.25, 3.0];
        let twice: fn(f64, f64, f64) -> f64 = |a, b, c| a * b + c;
        let mut more = 0;
        for seed in 0..400u64 {
            let code = program(seed, 10 + (seed % 60) as usize);
            let mut rng = Rng(seed + 7);
            let mem: Vec<f64> = (0..MEM)
                .map(|_| 0.5 + rng.below(1000) as f64 / 997.0)
                .collect();
            let want = eval_with(twice, &code, &mem, &consts);
            for pool in [4, 5, 8, 14, 30] {
                let mut a = allocator(pool);
                let plain = count(&run(&a, &code).0, is_fused);
                a.fuses = true;
                let (got, _) = run(&a, &code);
                let text = format!("seed {seed}, pool {pool}\n{code:?}\n{got:?}");
                assert_eq!(eval_with(twice, &got, &mem, &consts), want, "{text}");
                let fused = count(&got, is_fused);
                assert!(fused >= plain, "{text}");
                more += fused - plain;
                let (again, _) = run(&a, &got);
                assert_eq!(count(&again, is_fused), fused, "{text}");
            }
        }
        assert!(more > 0);
    }

    /// x0·x1 - x2·x3 - x4·x5 + x6·x7, the products computed first and saved to stack slots: all but
    /// one fused. A product that is read again, or an output, is not.
    #[test]
    fn fuses_far_products() {
        let slot = |i: u32| Loc::Stack(FIXED + i);
        let mut code = Vec::new();
        for i in 0..4 {
            code.push(load(0, Loc::Mem(2 * i)));
            code.push(load(1, Loc::Mem(2 * i + 1)));
            code.push(bi(BinOp::Times, 0, 0, 1));
            code.push(save(0, slot(i)));
        }
        code.push(load(0, slot(0)));
        for (i, op) in [(1, BinOp::Minus), (2, BinOp::Minus), (3, BinOp::Plus)] {
            code.push(load(1, slot(i)));
            code.push(bi(op, 0, 0, 1));
        }
        code.push(save(0, Loc::Mem(8)));
        let mut a = allocator(14);
        a.fuses = true;
        let mem: [f64; 10] = [1.1, 1.3, 1.7, 1.9, 2.3, 2.9, 3.1, 3.7, 0.0, 0.0];
        let (got, _) = run(&a, &code);
        assert_eq!((count(&got, is_fused), count(&got, is_times)), (3, 1));
        let want = (-mem[2]).mul_add(mem[3], mem[0] * mem[1]);
        let want = mem[6].mul_add(mem[7], (-mem[4]).mul_add(mem[5], want));
        assert_eq!(eval(&got, &mem, &[])[8], want.to_bits());

        // x2·x3 an output too: the first difference takes x0·x1; and x0·x1 too: it takes neither
        for (i, want) in [(1, (3, 1)), (0, (2, 2))] {
            code.push(load(0, slot(i)));
            code.push(save(0, Loc::Mem(9 + i)));
            let (got, _) = run(&a, &code);
            assert_eq!((count(&got, is_fused), count(&got, is_times)), want);
        }
    }

    /// the pass refuses what it cannot take: a call, a branch, a stack slot read before it is
    /// written, a write to the argument area
    #[test]
    fn refuses() {
        let a = allocator(14);
        let load = Instruction::Load {
            dst: Reg::Gen(0),
            loc: Loc::Mem(0),
        };
        for q in [
            Instruction::Call {
                label: "sin".into(),
                num_args: 1,
            },
            Instruction::Label { label: "l".into() },
            Instruction::Load {
                dst: Reg::Gen(1),
                loc: Loc::Stack(FIXED),
            },
            Instruction::Save {
                src: Reg::Gen(0),
                loc: Loc::Stack(FIXED - 1),
            },
        ] {
            assert!(a.build(&[load.clone(), q.clone()]).is_none(), "{q:?}");
        }
    }
}
