use std::path::PathBuf;

use serde_json::{json, Value};

use super::super::bridge::Pool;
use super::super::config::Config;
use super::super::dag::DagAllocator;
use super::super::expr::Expr;
use super::super::mir::{BinOp, FusedOp, UniOp};
use super::super::runnable::Application;
use super::super::symbol::Loc;
use super::super::utils::{fma, Reg};
use super::source::{self, Ops};
use super::trace::{text, trace, Traced};
use super::*;

type F = (&'static str, fn(f64) -> f64, fn(Traced) -> Traced);

macro_rules! functions {
    ($($f:ident),*) => { [$((stringify!($f), source::$f::<f64>, source::$f::<Traced>)),*] };
}

const FUNCTIONS: [F; 11] = functions![exp, ln, log10, sin, cos, sinh, cosh, tanh, coth, sech, csch];

fn limit(name: &str) -> Option<f64> {
    matches!(name, "sin" | "cos").then_some(source::TRIG_LIMIT)
}

fn dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("rust/libm")
}

/// equal bits, or two NaNs (whose sign and payload differ between the architectures)
fn same(a: f64, b: f64) -> bool {
    a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
}

/// arguments over the whole range of doubles and densely where the functions are not trivial;
/// below `limit`
fn inputs(limit: Option<f64>) -> Vec<f64> {
    let mut xs = vec![0.0, 5e-324, f64::MIN_POSITIVE, 2.2e-308, 1.0, f64::MAX];
    xs.extend([
        f64::INFINITY,
        f64::NAN,
        0.9999999999999999,
        709.782712893384,
    ]);
    xs.extend([710.4758600739439, 745.1332191019411, 745.1332191019412]);
    let mut s = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    };
    for _ in 0..1500 {
        xs.push(f64::from_bits(next() >> 1));
        for scale in [1.0, 4.0, 50.0, 760.0, 1e6] {
            xs.push((next() >> 11) as f64 / (1u64 << 53) as f64 * scale);
        }
        let k = (next() % 100_000) as f64;
        xs.push(k * std::f64::consts::FRAC_PI_2);
    }
    let minus: Vec<f64> = xs.iter().map(|x| -x).collect();
    xs.extend(minus);
    xs.retain(|x| limit.is_none_or(|l| x.abs() < l));
    xs
}

/// the shipped files are what the source gives
#[test]
fn up_to_date() {
    let write = std::env::var_os("SYMJIT_LIBM_WRITE").is_some();
    assert_eq!(FILES.len(), FUNCTIONS.len());
    for (name, _, f) in FUNCTIONS {
        let new = text(&trace(name, limit(name), f));
        let path = dir().join(format!("{name}.json"));
        if write {
            std::fs::write(&path, &new).unwrap();
        } else {
            let old = std::fs::read_to_string(&path).unwrap().replace('\r', "");
            assert!(
                old == new,
                "{name}.json is not up to date (see libm/mod.rs)"
            );
        }
    }
}

fn run(code: &[Instruction], consts: &[f64], x: f64) -> f64 {
    let mut regs = [f64::NAN; 256];
    let mut mem = [x, f64::NAN];
    let id = |r: &Reg| match r {
        Reg::Gen(r) => *r as usize,
        Reg::Ret => 254,
        Reg::Temp => 255,
        _ => unreachable!(),
    };
    regs[254] = x;
    for q in code {
        let (dst, v) = match q {
            Instruction::Load {
                dst,
                loc: Loc::Mem(k),
            } => (dst, mem[*k as usize]),
            Instruction::Save {
                src,
                loc: Loc::Mem(k),
            } => {
                mem[*k as usize] = regs[id(src)];
                continue;
            }
            Instruction::LoadConst { dst, idx } => (dst, consts[*idx as usize]),
            Instruction::Mov { dst, s1 } => (dst, regs[id(s1)]),
            Instruction::Uni { op, dst, s1 } => {
                let a = regs[id(s1)];
                let v = match op {
                    UniOp::Abs => Ops::abs(a),
                    UniOp::Neg => -a,
                    UniOp::Pow2i => a.pow2i(),
                    UniOp::GetExp => a.getexp(),
                    UniOp::GetMant => a.getmant(),
                    _ => unreachable!("{q:?}"),
                };
                (dst, v)
            }
            Instruction::Bi { op, dst, s1, s2 } => (dst, bi(*op, regs[id(s1)], regs[id(s2)])),
            Instruction::LoadConstMath { op, dst, s1, idx } => {
                let op = super::super::dag::arith(*op);
                (dst, bi(op, regs[id(s1)], consts[*idx as usize]))
            }
            Instruction::Fused { op, dst, a, b, c } => {
                let (a, b, c) = (regs[id(a)], regs[id(b)], regs[id(c)]);
                let v = match op {
                    FusedOp::MulAdd => fma(a, b, c),
                    FusedOp::MulSub => fma(a, b, -c),
                    FusedOp::NegMulAdd => fma(-a, b, c),
                    FusedOp::NegMulSub => fma(-a, b, -c),
                };
                (dst, v)
            }
            Instruction::Select {
                dst,
                cond,
                true_val,
                false_val,
            } => {
                let v = Ops::select(regs[id(cond)], regs[id(true_val)], regs[id(false_val)]);
                (dst, v)
            }
            _ => unreachable!("{q:?}"),
        };
        regs[id(dst)] = v;
    }
    if mem[1].is_nan() && !matches!(code.last(), Some(Instruction::Save { .. })) {
        regs[254]
    } else {
        mem[1]
    }
}

fn bi(op: BinOp, a: f64, b: f64) -> f64 {
    match op {
        BinOp::Plus => a + b,
        BinOp::Minus => a - b,
        BinOp::Times => a * b,
        BinOp::Divide => a / b,
        BinOp::LittleThan => a.lt(b),
        BinOp::And => a.and(b),
        BinOp::Or => a.or(b),
        BinOp::Xor => a.xor(b),
        BinOp::Min => Ops::min(a, b),
        BinOp::Max => Ops::max(a, b),
        _ => unreachable!(),
    }
}

/// The allocations: the registers every kernel has (14), and those of the wide kernels (AVX-512 30,
/// AArch64 and RISC-V 27)
fn pools() -> Vec<(String, DagAllocator)> {
    let mut pools = Vec::new();
    for ty in ["amd", "arm", "riscv"] {
        let mut config = Config::from_name(ty, 0).unwrap();
        config.set_avx512(true);
        for (name, pool) in [("portable", Pool::Portable), ("wide", Pool::Wide)] {
            pools.push((format!("{ty} {name}"), DagAllocator::new(&config, pool)));
        }
    }
    pools
}

/// Every fragment fits the registers of every kernel, uses no memory (`DagAllocator::fragment`), and
/// has the reference's bits, before and after the allocation
#[test]
fn allocated() {
    for (name, f, _) in FUNCTIONS {
        let frag = fragment(name).unwrap();
        assert_eq!(frag.limit, limit(name));
        let xs = inputs(None);
        let mut codes = vec![("the file".to_string(), frag.code.clone())];
        for (pool, dag) in pools() {
            let body = frag.body(&dag).unwrap_or_else(|e| panic!("{pool}: {e:#}"));
            codes.push((pool, body));
        }
        for (pool, code) in codes.iter() {
            println!("{name:6} {pool:14} {} instructions", code.len());
            for x in xs.iter() {
                let (got, want) = (run(code, &frag.consts, *x), f(*x));
                assert!(
                    same(got, want),
                    "{name}({x:e}) {pool}: {got:e}, not {want:e}"
                );
            }
        }
    }
    assert!(fragment("tan").is_none());
}

fn builtin(ty: &str) -> Config {
    let mut c = Config::from_name(ty, Config::builtin().opt).unwrap();
    c.set_symbolica(true);
    c.set_simd(true);
    c.set_fastmath(true);
    c.set_opt_level(2);
    c
}

/// x -> name(x), the fragment in place of a `floor`
fn application(name: &str, c: &Config, pool: Pool) -> Application {
    let model = super::super::compiler::Compiler::with_config(c.clone())
        .compile_params(&[], &[Expr::var("x").floor()], &[Expr::var("x")])
        .unwrap();
    let mut v: Value = serde_json::from_str(&model.to_json().unwrap()).unwrap();
    let frag = fragment(name).unwrap();
    let first = v["mir"]["consts"].as_array().unwrap().len() as u32;
    let consts = frag.consts.iter().map(|c| json!(json::const_bits(*c)));
    let consts: Vec<Value> = consts.collect();
    for part in ["/mir/consts", "/program/builder/consts"] {
        let part = v.pointer_mut(part).unwrap().as_array_mut().unwrap();
        part.extend(consts.clone());
    }
    let mut body = frag.body(&DagAllocator::new(c, pool)).unwrap();
    for q in body.iter_mut() {
        if let Instruction::LoadConst { idx, .. } | Instruction::LoadConstMath { idx, .. } = q {
            *idx += first;
        }
    }
    let code = v["mir"]["code"].as_array_mut().unwrap();
    let at = code.iter().position(|q| q["Uni"]["op"] == "Floor").unwrap();
    let floor = code[at]["Uni"].clone();
    let mov = |dst: &Value, s1: &Value| json!({"Mov": {"dst": dst, "s1": s1}});
    let mut new = vec![mov(&json!("Ret"), &floor["s1"])];
    new.extend(body.iter().map(|q| serde_json::to_value(q).unwrap()));
    new.push(mov(&floor["dst"], &json!("Ret")));
    code.splice(at..=at, new);
    Application::from_json(&v.to_string(), c).unwrap()
}

/// Every kernel this machine has, and the interpreter, give the reference's bits
#[test]
fn kernels() {
    // (without fused multiply-adds the kernels differ, and keep the C functions)
    if builtin("native").is_sse() {
        return;
    }
    let wide = !cfg!(target_arch = "x86_64"); // else only the AVX-512 kernel has the registers
    for (name, f, _) in FUNCTIONS {
        let xs = inputs(None);
        let want: Vec<f64> = xs.iter().map(|x| f(*x)).collect();
        for (ty, opt, simd512, pool) in [
            ("native", 1, false, Pool::Portable),
            ("native", 2, false, Pool::Portable),
            ("native", 2, true, Pool::Portable),
            ("native", 3, true, Pool::Portable),
            ("native", 2, false, Pool::Wide),
            ("bytecode", 2, false, Pool::Portable),
        ] {
            if matches!(pool, Pool::Wide) && !wide {
                continue;
            }
            for simd in [false, true] {
                let mut c = builtin(ty);
                c.set_opt_level(opt);
                c.enable_simd512(simd512);
                c.set_simd(simd);
                #[cfg(feature = "disasm")]
                c.set_verify(ty != "bytecode");
                let mut app = application(name, &c, pool);
                if simd {
                    app.prepare_simd();
                }
                let mut got = vec![0.0; xs.len()];
                if ty == "bytecode" {
                    app.evaluate_matrix(&xs, &mut got, xs.len()); // interprets
                } else {
                    assert_eq!(
                        app.compiled_simd.is_some(),
                        simd && !cfg!(target_arch = "riscv64")
                    );
                    app.seal().unwrap().evaluate_matrix(&xs, &mut got, xs.len());
                }
                for ((x, got), want) in xs.iter().zip(&got).zip(&want) {
                    assert!(
                        same(*got, *want),
                        "{name}({x:e}) {ty} opt{opt} simd={simd} simd512={simd512}: {got:e}, not {want:e}"
                    );
                }
            }
        }
    }
}

/// Zeros, infinities and NaN, and where the results overflow, underflow or reach their limits
#[test]
fn special_values() {
    const INF: f64 = f64::INFINITY;
    const NAN: f64 = f64::NAN;
    let table: &[(&str, &[(f64, f64)])] = &[
        (
            "exp",
            &[
                (0.0, 1.0),
                (-0.0, 1.0),
                (INF, INF),
                (-INF, 0.0),
                (709.782712893384, 1.797693134862273e308),
                (709.7827128933841, INF),
                (-745.1332191019411, 5e-324),
                (-745.1332191019412, 0.0),
                (f64::MAX, INF),
                (-f64::MAX, 0.0),
                (5e-324, 1.0),
            ],
        ),
        (
            "ln",
            &[
                (0.0, -INF),
                (-0.0, -INF),
                (1.0, 0.0),
                (INF, INF),
                (-INF, NAN),
                (-1.0, NAN),
                (-5e-324, NAN),
                (5e-324, -744.4400719213812),
                (f64::MAX, 709.782712893384),
            ],
        ),
        (
            "log10",
            &[
                (0.0, -INF),
                (-0.0, -INF),
                (1.0, 0.0),
                (INF, INF),
                (-INF, NAN),
                (-1.0, NAN),
                (10.0, 1.0),
                (1e22, 22.0),
                (0.1, -1.0),
            ],
        ),
        (
            "sin",
            &[
                (0.0, 0.0),
                (-0.0, -0.0),
                (5e-324, 5e-324),
                (-1e-300, -1e-300),
            ],
        ),
        (
            "cos",
            &[(0.0, 1.0), (-0.0, 1.0), (5e-324, 1.0), (1e-9, 1.0)],
        ),
        (
            "sinh",
            &[
                (0.0, 0.0),
                (-0.0, -0.0),
                (INF, INF),
                (-INF, -INF),
                (5e-324, 5e-324),
                (-5e-324, -5e-324),
                (710.4758600739439, 1.7976931348621744e308),
                (710.475860073944, INF),
                (-711.0, -INF),
            ],
        ),
        (
            "cosh",
            &[
                (0.0, 1.0),
                (-0.0, 1.0),
                (INF, INF),
                (-INF, INF),
                (710.4758600739439, 1.7976931348621744e308),
                (710.475860073944, INF),
            ],
        ),
        (
            "tanh",
            &[
                (0.0, 0.0),
                (-0.0, -0.0),
                (INF, 1.0),
                (-INF, -1.0),
                (5e-324, 5e-324),
                (-5e-324, -5e-324),
                (30.0, 1.0),
                (-f64::MAX, -1.0),
            ],
        ),
        (
            "coth",
            &[
                (0.0, INF),
                (-0.0, -INF),
                (INF, 1.0),
                (-INF, -1.0),
                (5e-324, INF),
                (30.0, 1.0),
            ],
        ),
        (
            "sech",
            &[
                (0.0, 1.0),
                (-0.0, 1.0),
                (INF, 0.0),
                (-INF, 0.0),
                (720.0, 4.06446160484e-313),
                (746.0, 0.0),
            ],
        ),
        (
            "csch",
            &[
                (0.0, INF),
                (-0.0, -INF),
                (INF, 0.0),
                (-INF, -0.0),
                (5e-324, INF),
                (746.0, 0.0),
                (-746.0, -0.0),
            ],
        ),
    ];
    for ((name, f, _), (n, rows)) in FUNCTIONS.iter().zip(table) {
        assert_eq!(name, n);
        assert!(f(NAN).is_nan(), "{name}(NaN)");
        for (x, want) in rows.iter() {
            let got = f(*x);
            let close = want.is_normal() && ((got - want) / want).abs() < 4e-16;
            let sub = want.is_subnormal() && (got - want).abs() < 1e-320;
            assert!(
                same(got, *want) || close || sub,
                "{name}({x:e}) = {got:e}, not {want:e}"
            );
        }
    }
}

fn bits(s: &str) -> f64 {
    f64::from_bits(u64::from_str_radix(s, 16).unwrap())
}

/// The errors at `points.txt`'s points, the worst that `points.py` found among others, in units of
/// the last place, below the bounds of the documentation
#[test]
fn accuracy() {
    let text = std::fs::read_to_string(dir().join("points.txt")).unwrap();
    let mut worst: HashMap<&str, (f64, f64, usize)> = HashMap::new();
    for line in text.lines().filter(|l| !l.starts_with('#')) {
        // the exact result is y + e ulp
        let [name, x, y, e]: [&str; 4] = line.split(' ').collect::<Vec<_>>().try_into().unwrap();
        let (x, y, e) = (bits(x), bits(y), bits(e));
        let f = FUNCTIONS.iter().find(|f| f.0 == name).unwrap().1;
        let ulp = f64::from_bits(y.abs().to_bits() + 1) - y.abs();
        let error = ((f(x) - y) / ulp - e).abs();
        let w = worst.entry(name).or_insert((0.0, 0.0, 0));
        w.2 += 1;
        if error > w.0 || error.is_nan() {
            (w.0, w.1) = (error, x);
        }
    }
    for (name, _, _) in FUNCTIONS {
        let (error, x, count) = worst[name];
        println!("{name:6} {error:.3} ulp at {x:e} ({count} points)");
        assert!(error <= bound(name), "{name}({x:e}): {error} ulp");
    }
}

/// in ulp, above the largest errors `points.py` found
fn bound(name: &str) -> f64 {
    match name {
        "exp" | "ln" | "log10" | "sin" | "cos" => 0.9,
        "tanh" | "cosh" => 1.5,
        "sinh" => 2.0,
        "coth" | "sech" | "csch" => 2.5,
        _ => unreachable!(),
    }
}

/// For `points.py`: the lines "name x" of the file SYMJIT_LIBM_EVAL, with the value of the function
#[test]
fn evaluate() {
    let Some(path) = std::env::var_os("SYMJIT_LIBM_EVAL") else {
        return;
    };
    let path = PathBuf::from(path);
    let mut out = String::new();
    for line in std::fs::read_to_string(&path).unwrap().lines() {
        let (name, x) = line.split_once(' ').unwrap();
        let f = FUNCTIONS.iter().find(|f| f.0 == name).unwrap().1;
        out += &format!("{name} {x} {:016x}\n", f(bits(x)).to_bits());
    }
    std::fs::write(path.with_extension("out"), out).unwrap();
}
