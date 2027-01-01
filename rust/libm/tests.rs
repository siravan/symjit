use std::path::PathBuf;

use serde_json::{json, Value};

use super::super::bridge::Pool;
use super::super::config::Config;
use super::super::dag::DagAllocator;
use super::super::expr::Expr;
use super::super::matrix::Matrix;
use super::super::mir::{BinOp, FusedOp, UniOp};
use super::super::runnable::Application;
use super::super::symbol::Loc;
use super::super::utils::{fma, Reg};
use super::source::{self, Ops};
use super::trace::{text, trace, trace_complex, Traced};
use super::*;

type F = (&'static str, fn(f64) -> f64, fn(Traced) -> Traced);

macro_rules! functions {
    ($($f:ident),*) => { [$((stringify!($f), source::$f::<f64>, source::$f::<Traced>)),*] };
}

const FUNCTIONS: [F; 18] = functions![
    exp, ln, log10, sin, cos, sinh, cosh, tanh, coth, sech, csch, tan, cot, sec, csc, arctan,
    arctanh, erf
];

type C = (
    &'static str,
    fn(f64, f64) -> (f64, f64),
    fn(Traced, Traced) -> (Traced, Traced),
    [f64; 2],
);

macro_rules! complex {
    ($($f:ident $limits:expr),*) => {
        [$((stringify!($f), source::$f::<f64>, source::$f::<Traced>, $limits)),*]
    };
}

/// below these the real functions of the parts are finite and accurate (`exp`: and not subnormal)
const TRIG: f64 = source::TRIG_LIMIT;

/// 2^1023: the sum of two parts below it is finite
const LARGE: f64 = f64::from_bits(0x7fe0_0000_0000_0000);

/// The complex functions, with the limits of the real and the imaginary part
const COMPLEX: [C; 34] = complex![
    cplx_exp [708.0, TRIG],
    cplx_sin [TRIG, 710.0],
    cplx_cos [TRIG, 710.0],
    cplx_sinh [710.0, TRIG],
    cplx_cosh [710.0, TRIG],
    cplx_tanh [710.0, TRIG],
    cplx_coth [710.0, TRIG],
    cplx_sech [710.0, TRIG],
    cplx_csch [710.0, TRIG],
    cplx_ln [LARGE, LARGE],
    cplx_log10 [LARGE, LARGE],
    cplx_exp_re [708.0, TRIG],
    cplx_sin_re [TRIG, 710.0],
    cplx_cos_re [TRIG, 710.0],
    cplx_sinh_re [710.0, TRIG],
    cplx_cosh_re [710.0, TRIG],
    cplx_tanh_re [710.0, TRIG],
    cplx_coth_re [710.0, TRIG],
    cplx_sech_re [710.0, TRIG],
    cplx_csch_re [710.0, TRIG],
    cplx_ln_re [LARGE, LARGE],
    cplx_log10_re [LARGE, LARGE],
    cplx_tan [TRIG, 710.0],
    cplx_cot [TRIG, 710.0],
    cplx_sec [TRIG, 710.0],
    cplx_csc [TRIG, 710.0],
    cplx_arctan [LARGE, LARGE],
    cplx_arctanh [LARGE, LARGE],
    cplx_tan_re [TRIG, 710.0],
    cplx_cot_re [TRIG, 710.0],
    cplx_sec_re [TRIG, 710.0],
    cplx_csc_re [TRIG, 710.0],
    cplx_arctan_re [LARGE, LARGE],
    cplx_arctanh_re [LARGE, LARGE]
];

fn limit(name: &str) -> Option<f64> {
    matches!(name, "sin" | "cos" | "tan" | "cot" | "sec" | "csc").then_some(source::TRIG_LIMIT)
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
    assert_eq!(FILES.len(), FUNCTIONS.len() + COMPLEX.len());
    let real = FUNCTIONS.map(|(name, _, f)| (name, trace(name, limit(name), f)));
    let complex = COMPLEX.map(|(name, _, f, limits)| (name, trace_complex(name, limits, f)));
    for (name, file) in real.into_iter().chain(complex) {
        let new = text(&file);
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
    interpret(code, consts, [x, f64::NAN], 1).0
}

/// the results of a fragment (`args` arguments in `Mem`) or of a funclet's body
fn interpret(code: &[Instruction], consts: &[f64], x: [f64; 2], args: usize) -> (f64, f64) {
    let mut regs = [f64::NAN; 256];
    let mut mem = [x[0], x[1], f64::NAN, f64::NAN];
    let id = |r: &Reg| match r {
        Reg::Gen(r) => *r as usize,
        Reg::Ret => 254,
        Reg::Temp => 255,
        _ => unreachable!(),
    };
    (regs[254], regs[255]) = (x[0], x[1]);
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
    if matches!(code.last(), Some(Instruction::Save { .. })) {
        (mem[args], mem[args + 1])
    } else {
        (regs[254], regs[255])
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
            pools.push((
                format!("{ty} {name}"),
                DagAllocator::for_funclets(&config, pool),
            ));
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
        assert_eq!(frag.limits, [limit(name), None]);
        let xs = inputs(None);
        let mut codes = vec![("the file".to_string(), frag.mir.code.iter().collect())];
        for (pool, dag) in pools() {
            let body = frag.body(&dag).unwrap_or_else(|e| panic!("{pool}: {e:#}"));
            codes.push((pool, body));
        }
        for (pool, code) in codes.iter() {
            println!("{name:6} {pool:14} {} instructions", code.len());
            for x in xs.iter() {
                let (got, want) = (run(code, &frag.mir.consts, *x), f(*x));
                assert!(
                    same(got, want),
                    "{name}({x:e}) {pool}: {got:e}, not {want:e}"
                );
            }
        }
    }
    assert!(fragment("arcsin").is_none());
}

/// Arguments of the complex function `name` below its limits: the parts over their whole range, tiny, next
/// to the poles, on the axes; real numbers for one of real arguments
fn complex_inputs(name: &str, limits: [f64; 2]) -> Vec<(f64, f64)> {
    let below = |k: usize| {
        let mut v = inputs(Some(limits[k]));
        v.retain(|x| !x.is_nan());
        v
    };
    let (re, im) = (below(0), below(1));
    let n = re.len().max(im.len());
    // (7919 is prime: all kinds of parts meet)
    let mut z: Vec<(f64, f64)> = (0..n)
        .map(|i| (re[i % re.len()], im[(i * 7919 + 13) % im.len()]))
        .collect();
    for a in [0.0, -0.0, 1e-300, 1e-160, 1.0, -21.9, 22.1, 400.0, -700.0] {
        for b in [0.0, -0.0, 1e-170, 0.5, std::f64::consts::FRAC_PI_2, -30.0] {
            z.push((a, b));
            z.push((b, a));
        }
    }
    if name.ends_with(REAL) {
        for (x, y) in z.iter_mut() {
            *y = 0f64.copysign(*y);
            // (a part of the second list may be over the other one's limit)
            *x = if x.abs() < limits[0] { *x } else { 1.0 };
        }
    }
    z
}

#[test]
fn complex_allocated() {
    for (name, f, _, limits) in COMPLEX {
        let frag = fragment(name).unwrap();
        assert_eq!(frag.limits, limits.map(Some));
        assert_eq!(frag.count_args(), 2);
        let mut codes = vec![("the file".to_string(), frag.mir.code.iter().collect())];
        for (pool, dag) in pools() {
            let body = frag.body(&dag).unwrap_or_else(|e| panic!("{pool}: {e:#}"));
            codes.push((pool, body));
        }
        for (pool, code) in codes.iter() {
            println!("{name:9} {pool:14} {} instructions", code.len());
            // a leaf, without memory
            assert!(!code
                .iter()
                .any(|q| matches!(q, Instruction::Call { .. } | Instruction::Branch { .. })));
            for (x, y) in complex_inputs(name, limits) {
                let (got, want) = (interpret(code, &frag.mir.consts, [x, y], 2), f(x, y));
                assert!(
                    same(got.0, want.0) && same(got.1, want.1),
                    "{name}({x:e}, {y:e}) {pool}: {got:?}, not {want:?}"
                );
            }
        }
    }
}

/// The fragments for real arguments: the real function's bits, and the imaginary part (a zero, with its
/// sign; of a logarithm also +-pi) of the complex function
#[test]
fn real_arguments() {
    for (name, f, _, limits) in COMPLEX.iter().filter(|c| c.0.ends_with(REAL)) {
        let op = name.trim_end_matches(REAL);
        let complex = COMPLEX.iter().find(|c| c.0 == op).unwrap();
        assert_eq!(complex.3, *limits);
        let real = FUNCTIONS
            .iter()
            .find(|c| format!("cplx_{}", c.0) == op)
            .unwrap()
            .1;
        for (x, y) in complex_inputs(name, *limits) {
            let (re, im) = f(x, y);
            let log = matches!(op, "cplx_ln" | "cplx_log10");
            let want = real(if log { x.abs() } else { x });
            // (the complex atanh goes on where the real one ends)
            let beyond = op == "cplx_arctanh" && x.abs() > 1.0;
            assert!(
                same(re, want) || (beyond && want.is_nan()),
                "{name}({x:e}): {re:e}, not {want:e}"
            );
            let want = (complex.1)(x, y);
            assert!(
                (re - want.0).abs() <= 1e-14 * want.0.abs()
                    || same(re, want.0)
                    || !want.0.is_finite(),
                "{name}({x:e}, {y:e}): {re:e}, not {want:?}"
            );
            // (a pole: the complex functions divide by zero, or by the square of a tiny number)
            if want.1.is_finite() {
                let near = (im - want.1).abs() <= 1e-15 * want.1.abs();
                assert!(
                    near && im.is_sign_negative() == want.1.is_sign_negative(),
                    "{name}({x:e}, {y:e}): {im:e} i, not {want:?}"
                );
            }
        }
    }
}

/// Zeros, the branch cut and the ends of the range of the complex logarithm
#[test]
fn complex_logarithm() {
    use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, LN_2, PI};
    let inf = f64::INFINITY;
    let tiny = 5e-324;
    for (x, y, re, im) in [
        (0.0, 0.0, -inf, 0.0),
        (0.0, -0.0, -inf, -0.0),
        (-0.0, 0.0, -inf, PI),
        (-0.0, -0.0, -inf, -PI),
        (1.0, 0.0, 0.0, 0.0),
        (-1.0, 0.0, 0.0, PI),
        (-1.0, -0.0, 0.0, -PI),
        (0.0, 2.0, LN_2, FRAC_PI_2),
        (0.0, -2.0, LN_2, -FRAC_PI_2),
        (1.0, 1.0, LN_2 / 2.0, FRAC_PI_4),
        (-1.0, 1.0, LN_2 / 2.0, 3.0 * FRAC_PI_4),
        (tiny, 0.0, -744.4400719213812, 0.0),
        (0.0, tiny, -744.4400719213812, FRAC_PI_2),
        (1.0, 1e-160, 5e-321, 1e-160),
        (2f64.powi(1022), tiny, 1022.0 * LN_2, 0.0),
    ] {
        let got = source::cplx_ln(x, y);
        let near = |a: f64, b: f64| same(a, b) || (a - b).abs() <= 2.0 * f64::EPSILON * b.abs();
        assert!(
            near(got.0, re) && near(got.1, im) && got.1.is_sign_negative() == im.is_sign_negative(),
            "ln({x:e}, {y:e}): {got:?}"
        );
    }
}

/// On the branch cuts, at the poles, next to them and far away, the complex atan and atanh agree with the
/// functions that the kernels call otherwise, whose results they stand next to in one array
#[test]
fn complex_inverse() {
    use super::super::code::VirtualTable;
    use std::f64::consts::{FRAC_PI_2, FRAC_PI_4};
    let inf = f64::INFINITY;
    type C2 = fn(f64, f64) -> (f64, f64);
    let functions: [(&str, C2, C2); 2] = [
        ("arctanh", source::cplx_arctanh, source::cplx_arctanh_re),
        ("arctan", source::cplx_arctan, source::cplx_arctan_re),
    ];
    for (name, f, f_re) in functions {
        for a in [
            0.0, 0.25, 0.75, 1.5, 2.0, 1e10, -0.25, -0.75, -1.5, -2.0, -1e10,
        ] {
            for zero in [0.0, -0.0] {
                for (x, y) in [(a, zero), (zero, a)] {
                    let mut want = num_complex::Complex::new(0.0, 0.0);
                    match name {
                        "arctan" => VirtualTable::cplx_atan(x, y, &mut want),
                        _ => VirtualTable::cplx_atanh(x, y, &mut want),
                    }
                    let near = |got: (f64, f64)| {
                        (got.0 - want.re).abs() < 1e-15 && (got.1 - want.im).abs() < 1e-15
                    };
                    assert!(
                        near(f(x, y)),
                        "{name}({x:e}, {y:e}): {:?}, not {want}",
                        f(x, y)
                    );
                    if y == 0.0 {
                        let got = f_re(x, y);
                        assert!(near(got), "{name}_re({x:e}, {y:e}): {got:?}, not {want}");
                        // the zero's sign too
                        let same_sign = got.1.is_sign_negative() == want.im.is_sign_negative();
                        assert!(same_sign || x == 0.0, "{name}({x:e}, {y:e}): {got:?}");
                    }
                }
            }
        }
    }
    for (x, y, re, im) in [
        (1.0, 0.0, inf, 0.0),
        (-1.0, 0.0, -inf, 0.0),
        (1.0, 5e-324, 372.5666095509706, FRAC_PI_4),
        (1.0, 1e-200, 230.60508288968455, FRAC_PI_4),
        (1e200, 1e200, 5e-201, FRAC_PI_2),
        (1e200, 1.0, 1e-200, FRAC_PI_2),
        (1.0, -1e300, 0.0, -FRAC_PI_2),
        (1e-20, 1e-20, 1e-20, 1e-20),
        (5e-324, 5e-324, 5e-324, 5e-324),
    ] {
        let near = |a: f64, b: f64| same(a, b) || (a - b).abs() <= 1e-15 * b.abs();
        let got = source::cplx_arctanh(x, y);
        assert!(
            near(got.0, re) && near(got.1, im),
            "atanh({x:e}, {y:e}): {got:?}"
        );
        let got = source::cplx_arctan(y, x);
        assert!(
            near(got.1, re) && near(got.0, im),
            "atan({y:e}, {x:e}): {got:?}"
        );
    }
}

/// The SIMD kernels of complex programs give the reference's bits
#[test]
fn complex_kernels() {
    use super::super::mir::MirKind;
    if builtin("native").is_sse() || cfg!(target_arch = "riscv64") {
        return; // no fused multiply-adds, or no SIMD kernels
    }
    let call = |name: &str, z: Expr| match name {
        "cplx_exp" => z.exp(),
        "cplx_sin" => z.sin(),
        "cplx_cos" => z.cos(),
        "cplx_sinh" => z.sinh(),
        "cplx_cosh" => z.cosh(),
        "cplx_tanh" => z.tanh(),
        "cplx_coth" => z.coth(),
        "cplx_sech" => z.sech(),
        "cplx_csch" => z.csch(),
        "cplx_ln" => z.ln(),
        "cplx_log10" => z.log10(),
        "cplx_tan" => z.tan(),
        "cplx_cot" => z.cot(),
        "cplx_sec" => z.sec(),
        "cplx_csc" => z.csc(),
        "cplx_arctan" => z.atan(),
        "cplx_arctanh" => z.atanh(),
        _ => unreachable!(),
    };
    for (name, f, _, limits) in COMPLEX {
        // The kernel takes a block of real arguments to the other fragment: those of `cplx_<name>_re` are
        // all real, and of the others' only some
        let op = name.trim_end_matches(REAL);
        let f_re = COMPLEX
            .iter()
            .find(|c| c.0 == format!("{op}{REAL}"))
            .unwrap()
            .1;
        let mut z = complex_inputs(name, limits);
        z.truncate(z.len() / 8 * 8); // whole blocks: the scalar kernel calls the C functions
        let args: Vec<f64> = z.iter().flat_map(|(x, y)| [*x, *y]).collect();
        for (opt, simd512, compress) in [
            (1, false, false),
            (2, true, false),
            (3, true, false),
            (3, false, true),
        ] {
            let mut c = builtin("native");
            c.set_complex(true);
            c.set_opt_level(opt);
            c.enable_simd512(simd512);
            c.set_compress(compress);
            c.set_inline_math(true);
            #[cfg(feature = "disasm")]
            c.set_verify(true);
            let mut app = super::super::compiler::Compiler::with_config(c)
                .compile_params(&[], &[call(op, Expr::var("z"))], &[Expr::var("z")])
                .unwrap();
            assert!(app.mirs.contains(MirKind::MathSimd));
            app.prepare_simd();
            assert!(app.compiled_simd.is_some());
            let mut got = vec![0.0; args.len()];
            app.seal()
                .unwrap()
                .evaluate_matrix(&args, &mut got, z.len());
            for ((x, y), got) in z.iter().zip(got.chunks(2)) {
                let is = |want: (f64, f64)| same(got[0], want.0) && same(got[1], want.1);
                let want = f(*x, *y);
                // (a real number: with `f_re` if the whole block is real)
                assert!(
                    is(want) || (*y == 0.0 && is(f_re(*x, *y))),
                    "{name}({x:e}, {y:e}) opt{opt} simd512={simd512}: {got:?}, not {want:?}"
                );
            }
        }
    }
}

/// The files are ordinary "symjit-application" files: each is a program of its own, with the reference's
/// bits below the limits, and fits the registers of every kernel
#[test]
fn files_are_applications() {
    if builtin("native").is_sse() {
        return;
    }
    let real = FUNCTIONS.map(|(name, f, _)| {
        let xs = inputs(limit(name)).into_iter().map(|x| (x, 0.0));
        let ys: Vec<(f64, f64)> = xs.clone().map(|(x, _)| (f(x), 0.0)).collect();
        (name, xs.collect::<Vec<_>>(), ys)
    });
    let complex = COMPLEX.map(|(name, f, _, limits)| {
        let xs = complex_inputs(name, limits);
        let ys = xs.iter().map(|(x, y)| f(*x, *y)).collect();
        (name, xs, ys)
    });
    for (name, xs, want) in real.into_iter().chain(complex) {
        let text = FILES.iter().find(|(n, _)| *n == name).unwrap().1;
        let args = fragment(name).unwrap().count_args();
        for (ty, simd512) in [("native", false), ("native", true), ("bytecode", false)] {
            let text = text.replace("\"ty\":\"native\"", &format!("\"ty\":\"{ty}\""));
            let text = text.replace(
                "\"use_simd\":true",
                &format!("\"use_simd\":true,\"enable_simd512\":{simd512}"),
            );
            let mut app = Application::from_json(&text, &Config::builtin())
                .unwrap_or_else(|e| panic!("{name}: {e:#}"));
            assert_eq!(app.compiled.is_some(), ty == "native", "{name}: scalar");
            let simd = ty == "native" && !cfg!(target_arch = "riscv64");
            assert_eq!(app.compiled_simd.is_some(), simd, "{name}: simd");
            let n = xs.len();
            let part = |k: usize| xs.iter().map(move |x| if k == 0 { x.0 } else { x.1 });
            let mut inputs: Vec<f64> = (0..args).flat_map(part).collect();
            let mut outs = vec![f64::NAN; args * n];
            let mut states = Matrix::from_buf(&mut inputs, args, n);
            let mut obs = Matrix::from_buf(&mut outs, args, n);
            app.exec_vectorized(&mut states, &mut obs);
            for (i, (x, want)) in xs.iter().zip(&want).enumerate() {
                let got = (outs[i], if args == 2 { outs[n + i] } else { 0.0 });
                assert!(
                    same(got.0, want.0) && same(got.1, want.1),
                    "{name}{x:?} {ty} simd512={simd512}: {got:?}, not {want:?}"
                );
            }
        }
    }
}

/// A file without its limits, or with a misspelt or wrong one, is an error
#[test]
fn bad_files() {
    let good = FILES.iter().find(|(n, _)| *n == "sin").unwrap().1;
    assert!(Fragment::parse(good).is_ok());
    for (from, to, error) in [
        ("\"limits\":", "\"limit\":", "unknown field `limit`"),
        (
            ",\"limits\":[\"0x41d0000000000000\"]",
            "",
            "missing field `limits`",
        ),
        ("[\"0x41d0000000000000\"]", "[]", "sin: 0 limits"),
        ("[\"0x41d0000000000000\"]", "[null,null]", "sin: 2 limits"),
        ("[\"0x41d0000000000000\"]", "[\"2e9\"]", "invalid constant"),
        (
            "\"function\":",
            "\"functions\":",
            "the JSON has no \"function\"",
        ),
        (
            "\"format_version\": 3",
            "\"format_version\": 99",
            "version 99",
        ),
        (
            "symjit-application",
            "symjit-fragment",
            "not a symjit-application file",
        ),
        (
            "\"complexified\": false",
            "\"complexified\": true",
            "complexified is true",
        ),
    ] {
        assert!(good.contains(from), "{from}");
        let e = match Fragment::parse(&good.replacen(from, to, 1)) {
            Ok(_) => panic!("{to} is accepted"),
            Err(e) => format!("{e:#}"),
        };
        assert!(e.contains(error), "{e}, not {error}");
    }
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
    let consts = frag.mir.consts.iter().map(|c| json!(json::const_bits(*c)));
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
        (
            "tan",
            &[
                (0.0, 0.0),
                (-0.0, -0.0),
                (5e-324, 5e-324),
                (-1e-300, -1e-300),
                (std::f64::consts::FRAC_PI_2, 1.633123935319537e16),
            ],
        ),
        (
            "cot",
            &[
                (0.0, INF),
                (-0.0, -INF),
                (5e-324, INF),
                (-1e-300, -1e300),
                (std::f64::consts::FRAC_PI_2, 6.123233995736766e-17),
            ],
        ),
        (
            "sec",
            &[(0.0, 1.0), (-0.0, 1.0), (5e-324, 1.0), (1e-9, 1.0)],
        ),
        (
            "csc",
            &[(0.0, INF), (-0.0, -INF), (5e-324, INF), (-1e-300, -1e300)],
        ),
        (
            "arctan",
            &[
                (0.0, 0.0),
                (-0.0, -0.0),
                (5e-324, 5e-324),
                (-5e-324, -5e-324),
                (1.0, std::f64::consts::FRAC_PI_4),
                (INF, std::f64::consts::FRAC_PI_2),
                (-INF, -std::f64::consts::FRAC_PI_2),
                (f64::MAX, std::f64::consts::FRAC_PI_2),
            ],
        ),
        (
            "arctanh",
            &[
                (0.0, 0.0),
                (-0.0, -0.0),
                (5e-324, 5e-324),
                (-5e-324, -5e-324),
                (0.5, 0.5493061443340549),
                (0.9999999999999999, 18.714973875118524),
                (1.0, INF),
                (-1.0, -INF),
                (1.0000000000000002, NAN),
                (-2.0, NAN),
                (INF, NAN),
                (-INF, NAN),
            ],
        ),
        (
            "erf",
            &[
                (0.0, 0.0),
                (-0.0, -0.0),
                (5e-324, 5e-324),
                (-5e-324, -5e-324),
                (1e-300, 1.1283791670955126e-300),
                (0.84375, 0.7672256612323416),
                (1.25, 0.9229001282564583),
                (2.857142857142857, 0.9999466876886117),
                (1.0, 0.8427007929497149),
                (5.0, 0.9999999999984626),
                (5.9, 0.9999999999999999),
                (6.0, 1.0),
                (-30.0, -1.0),
                (INF, 1.0),
                (-INF, -1.0),
                (f64::MAX, 1.0),
            ],
        ),
    ];
    assert_eq!(FUNCTIONS.len(), table.len());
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

/// The same for the complex functions, each part of the result on its own (`points_complex.txt`)
#[test]
fn complex_accuracy() {
    let text = std::fs::read_to_string(dir().join("points_complex.txt")).unwrap();
    let mut worst: HashMap<&str, (f64, f64, f64, usize)> = HashMap::new();
    for line in text.lines().filter(|l| !l.starts_with('#')) {
        let (name, rest) = line.split_once(' ').unwrap();
        let v: Vec<f64> = rest.split(' ').map(bits).collect();
        let f = COMPLEX.iter().find(|f| f.0 == name).unwrap().1;
        let got = f(v[0], v[1]);
        let w = worst.entry(name).or_insert((0.0, 0.0, 0.0, 0));
        w.3 += 1;
        for (got, y, e) in [(got.0, v[2], v[3]), (got.1, v[4], v[5])] {
            let ulp = f64::from_bits(y.abs().to_bits() + 1) - y.abs();
            let error = ((got - y) / ulp - e).abs();
            if error > w.0 || error.is_nan() {
                (w.0, w.1, w.2) = (error, v[0], v[1]);
            }
        }
    }
    // (those of real arguments: `real_arguments`)
    for (name, _, _, _) in COMPLEX.iter().filter(|c| !c.0.ends_with(REAL)) {
        let (error, x, y, count) = worst[name];
        println!("{name:9} {error:.3} ulp at ({x:e}, {y:e}) ({count} points)");
        assert!(error <= bound(name), "{name}({x:e}, {y:e}): {error} ulp");
    }
}

/// in ulp, above the largest errors `points.py` found
fn bound(name: &str) -> f64 {
    match name {
        "exp" | "ln" | "log10" | "sin" | "cos" => 0.9,
        "tan" | "cot" | "sec" | "csc" | "arctan" | "arctanh" => 0.9,
        "erf" => 0.9,
        "tanh" | "cosh" => 1.5,
        "sinh" => 2.0,
        "coth" | "sech" | "csch" => 2.5,
        "cplx_exp" => 2.5,
        "cplx_sin" | "cplx_cos" | "cplx_sinh" | "cplx_cosh" => 3.0,
        "cplx_tanh" | "cplx_coth" | "cplx_sech" | "cplx_csch" => 6.0,
        "cplx_tan" | "cplx_cot" | "cplx_sec" | "cplx_csc" => 6.0,
        "cplx_ln" | "cplx_log10" => 3.0,
        "cplx_arctan" | "cplx_arctanh" => 7.5,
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
        if let Some(f) = COMPLEX.iter().find(|f| f.0 == name) {
            let (x, y) = x.split_once(' ').unwrap();
            let (re, im) = f.1(bits(x), bits(y));
            out += &format!("{name} {:016x} {:016x}\n", re.to_bits(), im.to_bits());
            continue;
        }
        let f = FUNCTIONS.iter().find(|f| f.0 == name).unwrap().1;
        out += &format!("{name} {x} {:016x}\n", f(bits(x)).to_bits());
    }
    std::fs::write(path.with_extension("out"), out).unwrap();
}
