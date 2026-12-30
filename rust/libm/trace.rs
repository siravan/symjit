//! The functions of `source.rs` as fragments: `Ops` on values that write an instruction each

use std::cell::RefCell;

use super::super::config::{Config, DAG};
use super::super::mir::{json, BinOp, FusedOp, Instruction, Mir, UniOp};
use super::super::symbol::Loc;
use super::super::utils::Reg;
use super::source::Ops;
use super::Fragment;

#[derive(Default)]
struct Trace {
    code: Vec<Instruction>,
    consts: Vec<f64>,
    loaded: Vec<(u64, u8)>, // the constants and their registers
    count: u8,              // the registers used
}

thread_local! {
    static TRACE: RefCell<Trace> = RefCell::default();
}

/// a value: its register, or a constant, which is loaded at its first use
#[derive(Clone, Copy)]
pub enum Traced {
    Value(u8),
    Const(f64),
}

impl Trace {
    fn fresh(&mut self) -> u8 {
        let r = self.count;
        assert!(r < 254, "a fragment has more values than register names");
        self.count += 1;
        r
    }

    fn reg(&mut self, v: Traced) -> Reg {
        let c = match v {
            Traced::Value(r) => return Reg::Gen(r),
            Traced::Const(c) => c,
        };
        if let Some((_, r)) = self.loaded.iter().find(|(b, _)| *b == c.to_bits()) {
            return Reg::Gen(*r);
        }
        let r = self.fresh();
        self.code.push(Instruction::LoadConst {
            dst: Reg::Gen(r),
            idx: self.consts.len() as u32,
        });
        self.consts.push(c);
        self.loaded.push((c.to_bits(), r));
        Reg::Gen(r)
    }
}

fn emit<const N: usize>(args: [Traced; N], f: impl Fn(Reg, [Reg; N]) -> Instruction) -> Traced {
    TRACE.with_borrow_mut(|t| {
        let args = args.map(|a| t.reg(a));
        let dst = t.fresh();
        t.code.push(f(Reg::Gen(dst), args));
        Traced::Value(dst)
    })
}

fn uni(op: UniOp, a: Traced) -> Traced {
    emit([a], |dst, [s1]| Instruction::Uni { op, dst, s1 })
}

fn bi(op: BinOp, a: Traced, b: Traced) -> Traced {
    emit([a, b], |dst, [s1, s2]| Instruction::Bi { op, dst, s1, s2 })
}

fn fused(op: FusedOp, a: Traced, b: Traced, c: Traced) -> Traced {
    emit([a, b, c], |dst, [a, b, c]| Instruction::Fused {
        op,
        dst,
        a,
        b,
        c,
    })
}

impl Ops for Traced {
    fn lit(self, v: f64) -> Traced {
        Traced::Const(v)
    }
    fn add(self, b: Traced) -> Traced {
        bi(BinOp::Plus, self, b)
    }
    fn sub(self, b: Traced) -> Traced {
        bi(BinOp::Minus, self, b)
    }
    fn mul(self, b: Traced) -> Traced {
        bi(BinOp::Times, self, b)
    }
    fn div(self, b: Traced) -> Traced {
        bi(BinOp::Divide, self, b)
    }
    fn fma(self, b: Traced, c: Traced) -> Traced {
        fused(FusedOp::MulAdd, self, b, c)
    }
    fn fnma(self, b: Traced, c: Traced) -> Traced {
        fused(FusedOp::NegMulAdd, self, b, c)
    }
    fn lt(self, b: Traced) -> Traced {
        bi(BinOp::LittleThan, self, b)
    }
    fn select(mask: Traced, a: Traced, b: Traced) -> Traced {
        emit([mask, a, b], |dst, [cond, true_val, false_val]| {
            Instruction::Select {
                dst,
                cond,
                true_val,
                false_val,
            }
        })
    }
    fn min(self, b: Traced) -> Traced {
        bi(BinOp::Min, self, b)
    }
    fn max(self, b: Traced) -> Traced {
        bi(BinOp::Max, self, b)
    }
    fn abs(self) -> Traced {
        uni(UniOp::Abs, self)
    }
    fn and(self, b: Traced) -> Traced {
        bi(BinOp::And, self, b)
    }
    fn or(self, b: Traced) -> Traced {
        bi(BinOp::Or, self, b)
    }
    fn xor(self, b: Traced) -> Traced {
        bi(BinOp::Xor, self, b)
    }
    fn pow2i(self) -> Traced {
        uni(UniOp::Pow2i, self)
    }
    fn getexp(self) -> Traced {
        uni(UniOp::GetExp, self)
    }
    fn getmant(self) -> Traced {
        uni(UniOp::GetMant, self)
    }
}

/// The registers of an instruction that a trace writes: the one written, and those read
fn registers(q: &mut Instruction) -> (Option<&mut Reg>, Vec<&mut Reg>) {
    match q {
        Instruction::Load { dst, .. } | Instruction::LoadConst { dst, .. } => (Some(dst), vec![]),
        Instruction::Uni { dst, s1, .. } => (Some(dst), vec![s1]),
        Instruction::Bi { dst, s1, s2, .. } => (Some(dst), vec![s1, s2]),
        Instruction::Fused { dst, a, b, c, .. } => (Some(dst), vec![a, b, c]),
        Instruction::Select {
            dst,
            cond,
            true_val,
            false_val,
        } => (Some(dst), vec![cond, true_val, false_val]),
        Instruction::Save { src, .. } => (None, vec![src]),
        q => unreachable!("{q:?} in a trace"),
    }
}

fn number(r: &Reg) -> usize {
    match r {
        Reg::Gen(r) => *r as usize,
        r => unreachable!("{r:?} in a trace"),
    }
}

/// Gives the registers, one for each value, new numbers: a value's register is free again after its last
/// use. A program that `Application::from_json` loads has only the registers of a kernel. (The
/// kernels of the library do not depend on the numbers: `DagAllocator` follows the values.)
fn reuse_registers(code: &mut [Instruction]) {
    let mut last = [0; 256];
    for (ip, q) in code.iter_mut().enumerate() {
        let (dst, args) = registers(q);
        for r in args.into_iter().chain(dst) {
            last[number(r)] = ip;
        }
    }
    let (mut new, mut used) = ([0; 256], [false; 256]);
    for (ip, q) in code.iter_mut().enumerate() {
        let (dst, args) = registers(q);
        for r in args {
            let old = number(r);
            *r = Reg::Gen(new[old]);
            if last[old] == ip {
                used[new[old] as usize] = false;
            }
        }
        if let Some(r) = dst {
            let old = number(r);
            let free = used.iter().position(|u| !u).unwrap();
            assert!(free < 27, "more registers than an ARM or RISC-V kernel has");
            new[old] = free as u8;
            used[free] = last[old] > ip;
            *r = Reg::Gen(new[old]);
        }
    }
}

/// The fragment of `f`, whose arguments are in `Mem(0..N)` and whose results go to the next N
fn record<const N: usize>(
    name: &str,
    limits: [Option<f64>; 2],
    f: impl Fn([Traced; N]) -> [Traced; N],
) -> Fragment {
    TRACE.set(Trace::default());
    let mut at = 0;
    let args = [(); N].map(|_| {
        TRACE.with_borrow_mut(|t| {
            let r = t.fresh();
            t.code.push(Instruction::Load {
                dst: Reg::Gen(r),
                loc: Loc::Mem(at),
            });
            at += 1;
            Traced::Value(r)
        })
    });
    for y in f(args) {
        TRACE.with_borrow_mut(|t| {
            let src = t.reg(y);
            t.code.push(Instruction::Save {
                src,
                loc: Loc::Mem(at),
            });
        });
        at += 1;
    }
    let mut t = TRACE.take();
    reuse_registers(&mut t.code);
    let mut mir = Mir::new(Config::builtin());
    for q in t.code.iter() {
        mir.code.push(q);
    }
    mir.consts = t.consts;
    Fragment {
        name: name.into(),
        limits,
        mir,
    }
}

pub fn trace(name: &str, limit: Option<f64>, f: fn(Traced) -> Traced) -> Fragment {
    record(name, [limit, None], |[x]| [f(x)])
}

/// of a complex function, of the real and the imaginary part
pub fn trace_complex(
    name: &str,
    limits: [f64; 2],
    f: fn(Traced, Traced) -> (Traced, Traced),
) -> Fragment {
    record(name, limits.map(Some), |[x, y]| {
        let (re, im) = f(x, y);
        [re, im]
    })
}

/// The file's text (`mir/json.rs`): a line for each constant and instruction. It has no version of symjit,
/// and of the configuration only what is not 0 or false, so that it changes only with the function. The option
/// `dag` (in `opt_ext`) is for the file loaded alone: its registers are then allocated for the kernels at
/// hand, of which AVX's have 14.
pub fn text(frag: &Fragment) -> String {
    fn json<T: serde::Serialize>(x: &T) -> String {
        serde_json::to_string(x).unwrap()
    }
    fn lines<T: serde::Serialize>(items: &[T]) -> String {
        let items: Vec<String> = items.iter().map(|q| format!("      {}", json(q))).collect();
        items.join(",\n")
    }
    let n = frag.count_args();
    let consts: Vec<String> = frag
        .mir
        .consts
        .iter()
        .map(|c| json::const_bits(*c))
        .collect();
    let limits = frag.limits[..n].iter();
    let function = json::Function {
        name: frag.name.clone(),
        limits: limits.map(|l| l.map(json::const_bits)).collect(),
    };
    format!(
        r#"{{
  "format": {format},
  "format_version": 3,
  "function": {function},
  "program": {{
    "config": {{"ty":"native","options":{{"use_simd":true,"cse":true,"fastmath":true,"compact":true,"opt_level":2,"stack_limit":1048576,"num_args":64,"opt_ext":{dag}}}}},
    "count_states": {n},
    "count_params": 0,
    "count_obs": {n},
    "count_diffs": 0,
    "count_loops": 0,
    "builder": {{"count_loops":0,"count_stack":80,"ft":[],"consts":{consts}}}
  }},
  "calls": {{}},
  "prepared": {{"compiled":true,"fast":false,"simd":true}},
  "reals": [],
  "mir": {{
    "complexified": false,
    "labels": {{}},
    "consts": [
{const_lines}
    ],
    "code": [
{code}
    ]
  }}
}}
"#,
        format = json(&json::FORMAT),
        function = json(&function),
        dag = DAG,
        consts = json(&consts),
        const_lines = lines(&consts),
        code = lines(&frag.mir.code.iter().collect::<Vec<_>>()),
    )
}
