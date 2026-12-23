//! The functions of `source.rs` as fragments: `Ops` on values that write an instruction each

use std::cell::RefCell;

use super::super::mir::{json, BinOp, FusedOp, Instruction, UniOp};
use super::super::symbol::Loc;
use super::super::utils::Reg;
use super::source::Ops;
use super::File;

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

/// The fragment of `f`, whose arguments are in `Mem(0..N)` and whose results go to the next N
fn record<const N: usize>(
    name: &str,
    limits: [Option<f64>; 2],
    f: impl Fn([Traced; N]) -> [Traced; N],
) -> File {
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
    let t = TRACE.take();
    File {
        name: name.into(),
        limit: limits[0],
        limit_im: limits[1],
        consts: t.consts.iter().map(|c| json::const_bits(*c)).collect(),
        code: t.code,
    }
}

pub fn trace(name: &str, limit: Option<f64>, f: fn(Traced) -> Traced) -> File {
    record(name, [limit, None], |[x]| [f(x)])
}

/// of a complex function, of the real and the imaginary part
pub fn trace_complex(
    name: &str,
    limits: [f64; 2],
    f: fn(Traced, Traced) -> (Traced, Traced),
) -> File {
    record(name, limits.map(Some), |[x, y]| {
        let (re, im) = f(x, y);
        [re, im]
    })
}

/// The file's text: a line for each constant and instruction
pub fn text(file: &File) -> String {
    fn lines<T: serde::Serialize>(items: &[T]) -> String {
        let items: Vec<String> = items
            .iter()
            .map(|q| format!("    {}", serde_json::to_string(q).unwrap()))
            .collect();
        items.join(",\n")
    }
    format!(
        "{{\n  \"name\": {:?},\n  \"limit\": {},\n{}  \"consts\": [\n{}\n  ],\n  \"code\": [\n{}\n  ]\n}}\n",
        file.name,
        serde_json::to_string(&file.limit).unwrap(),
        file.limit_im.map_or(String::new(), |l| {
            format!("  \"limit_im\": {},\n", serde_json::to_string(&l).unwrap())
        }),
        lines(&file.consts),
        lines(&file.code)
    )
}
