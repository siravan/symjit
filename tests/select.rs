//! `Instruction::Select` (`IfElse` with its condition in a register), `BinOp::Min` and `Max`, bit for bit on every kernel
//! and the bytecode interpreter, with every aliasing of its registers. The programs are MIR written
//! by hand and loaded as JSON (`Application::from_json`), as pacrunner's fragments are.
mod common;
use common::base_config;

use anyhow::Result;
use num_complex::Complex;
use serde_json::{json, Value};
use symjit::{var, Application, Compiler, Config, Expr, F32Kernel, Storage};

/// (dst, cond, true_val, false_val): x, y, t, f and x < y are in Gen(0) to Gen(4)
const SHAPES: [[u8; 4]; 6] = [
    [0, 4, 2, 3],
    [4, 4, 2, 3],
    [2, 4, 2, 3],
    [3, 4, 2, 3],
    [0, 4, 2, 2],
    [4, 4, 2, 2],
];

/// the mask itself as a value (real programs: a complex mask's imaginary part is unspecified)
const MASK_SHAPES: [[u8; 4]; 4] = [[0, 4, 4, 3], [4, 4, 4, 3], [0, 4, 2, 4], [4, 4, 2, 4]];

type Variant = (&'static str, fn(&mut Config));

fn variants() -> Vec<Variant> {
    vec![
        ("opt0", |c| c.set_opt_level(0)),
        ("opt2", |c| c.set_opt_level(2)),
        ("opt3", |c| c.set_opt_level(3)),
        ("dag", |c| c.set_dag(true)),
        ("no-simd", |c| c.set_simd(false)),
        ("simd512", |c| c.enable_simd512(true)),
        ("simd512-opt3", |c| {
            c.enable_simd512(true);
            c.set_opt_level(3)
        }),
    ]
}

fn config(complex: bool, variant: fn(&mut Config)) -> Config {
    let mut c = base_config(); // `symbolica`: the inputs are parameters
    c.set_opt_level(2);
    c.set_simd(true);
    c.set_complex(complex);
    variant(&mut c);
    c
}

fn gen_(n: u8) -> Value {
    json!({ "Gen": n })
}

fn select([dst, cond, t, f]: [u8; 4]) -> Value {
    json!({"Select": {"dst": gen_(dst), "cond": gen_(cond), "true_val": gen_(t), "false_val": gen_(f)}})
}

/// The program (x, y, t, f) -> (`op`'s Gen(dst), a value `op` must leave alone), as JSON:
/// x < y is in Gen(4) before `op`
fn program(c: &Config, op: Value, dst: u8, ty: Option<&str>) -> Result<Value> {
    let xs = ["x", "y", "t", "f"].map(var);
    let outs = [&xs[0] + &xs[1], &xs[2] + &xs[3]];
    let model = Compiler::with_config(c.clone()).compile_params(&[], &outs, &xs)?;
    let mut v = model.save_json()?;
    let k = if c.is_complex() { 2 } else { 1 };
    let mut code: Vec<Value> = (0..4u8)
        .map(|i| json!({"Load": {"dst": gen_(i), "loc": {"Param": k * i as u32}}}))
        .collect();
    let kept = if dst == 2 { 3 } else { 2 };
    code.push(json!({"Bi": {"op": "LittleThan", "dst": gen_(4), "s1": gen_(0), "s2": gen_(1)}}));
    code.push(op);
    code.push(json!({"Save": {"src": gen_(dst), "loc": {"Mem": 0}}}));
    code.push(json!({"Save": {"src": gen_(kept), "loc": {"Mem": k}}}));
    code.push(json!("End"));
    v["mir"]["code"] = code.into();
    v["format_version"] = 3.into();
    if let Some(ty) = ty {
        v["program"]["config"]["ty"] = ty.into();
    }
    Ok(v)
}

/// rows of (x, y, t, f): x < y, x = y, x > y, NaN, with special values to select
fn rows() -> Vec<[f64; 4]> {
    let nan = f64::from_bits(0x7ff8_0000_0000_1234);
    let vals = [1.5, -0.0, 0.0, nan, f64::NEG_INFINITY, 5e-324, -7.25];
    let conds = [
        (1.0, 2.0),
        (2.0, 2.0),
        (3.0, 2.0),
        (f64::NAN, 2.0),
        (2.0, f64::NAN),
        (-0.0, 0.0),
    ];
    (0..85)
        .map(|i| {
            let (x, y) = conds[(i * 5 + i / 6) % conds.len()];
            [x, y, vals[i % 7], vals[(i / 7 + i + 1) % 7]]
        })
        .collect()
}

/// the value of register `r` before the operation
fn reg(row: &[f64; 4], r: u8) -> u64 {
    match r {
        4 if row[0] < row[1] => !0,
        4 => 0,
        r => row[r as usize].to_bits(),
    }
}

fn check_real(
    name: &str,
    c: &Config,
    op: Value,
    dst: u8,
    want: impl Fn(&[f64; 4]) -> u64,
) -> Result<()> {
    let rows = rows();
    let n = rows.len();
    let xs = rows.concat();
    let kept = if dst == 2 { 3 } else { 2 };
    let check = |what: &str, i: usize, got: &[f64]| {
        let tag = format!("{name} {op} {what} {:?}", rows[i]);
        assert_eq!(got[0].to_bits(), want(&rows[i]), "{tag}: {got:?}");
        assert_eq!(
            got[1].to_bits(),
            reg(&rows[i], kept),
            "{tag}: the other value"
        );
    };

    let interp = Application::load_json(&program(c, op.clone(), dst, Some("bytecode"))?, c, 0)?;
    let mut outs = vec![0.0; 2 * n];
    interp.evaluate_matrix(&xs, &mut outs, n);
    (0..n).for_each(|i| check("bytecode", i, &outs[2 * i..]));

    let mut app = Application::load_json(&program(c, op.clone(), dst, None)?, c, 0)?;
    app.prepare_simd();
    let app = app.seal()?;
    for (i, row) in rows.iter().enumerate() {
        let mut out = [0.0; 2];
        app.evaluate(row, &mut out);
        check("scalar", i, &out);
    }
    // the SIMD kernel, and the scalar one for the tail
    let mut outs = vec![0.0; 2 * n];
    app.evaluate_matrix(&xs, &mut outs, n);
    (0..n).for_each(|i| check("matrix", i, &outs[2 * i..]));
    Ok(())
}

#[test]
fn real_kernels() -> Result<()> {
    for (name, variant) in variants() {
        let c = config(false, variant);
        for s in SHAPES.iter().chain(&MASK_SHAPES) {
            check_real(name, &c, select(*s), s[0], |row| {
                reg(row, if row[0] < row[1] { s[2] } else { s[3] })
            })?;
        }
    }
    Ok(())
}

/// `BinOp::AndNot` is `!s1 & s2` everywhere (the ARM generators computed `s1 & !s2`)
#[test]
fn and_not() -> Result<()> {
    for (name, variant) in variants() {
        let c = config(false, variant);
        for (dst, s1, s2) in [
            (0, 4, 2),
            (4, 4, 2),
            (2, 4, 2),
            (0, 2, 4),
            (4, 2, 4),
            (0, 2, 3),
        ] {
            let op =
                json!({"Bi": {"op": "AndNot", "dst": gen_(dst), "s1": gen_(s1), "s2": gen_(s2)}});
            check_real(name, &c, op, dst, |row| !reg(row, s1) & reg(row, s2))?;
        }
    }
    Ok(())
}

/// (dst, s1, s2) of a `min` or `max`: x, y, t, f in Gen(0) to Gen(3)
const PAIRS: [[u8; 3]; 7] = [
    [4, 0, 1],
    [0, 0, 1],
    [1, 0, 1],
    [4, 2, 3],
    [2, 2, 3],
    [3, 2, 3],
    [4, 2, 2],
];

fn bi(op: &str, [dst, s1, s2]: [u8; 3]) -> Value {
    json!({"Bi": {"op": op, "dst": gen_(dst), "s1": gen_(s1), "s2": gen_(s2)}})
}

/// `min` is `s1 < s2 ? s1 : s2` and `max` `s1 > s2 ? s1 : s2` everywhere (x86's `minsd`, `maxsd`):
/// whether s1 is taken
fn takes_s1(op: &str, a: f64, b: f64) -> bool {
    if op == "Min" {
        a < b
    } else {
        a > b
    }
}

#[test]
fn min_max() -> Result<()> {
    for (name, variant) in variants() {
        let c = config(false, variant);
        for op in ["Min", "Max"] {
            for p in PAIRS {
                check_real(name, &c, bi(op, p), p[0], |row| {
                    let (a, b) = (reg(row, p[1]), reg(row, p[2]));
                    if takes_s1(op, f64::from_bits(a), f64::from_bits(b)) {
                        a
                    } else {
                        b
                    }
                })?;
            }
        }
    }
    Ok(())
}

/// `Expr::min` and `max` compile to the instructions, not to selects, and give their rule.
#[test]
fn min_max_from_expressions() -> Result<()> {
    for complex in [false, true] {
        let c = config(complex, |_| {});
        let (x, y) = (var("x"), var("y"));
        let app = Compiler::with_config(c).compile_params(&[], &[x.min(&y), x.max(&y)], &[x, y])?;
        let text = app.to_json()?;
        assert!(text.contains("\"Min\"") && text.contains("\"Max\""));
        assert!(!text.contains("IfElse"), "{text}");
    }
    Ok(())
}

/// Complexified and fast-complex kernels: the real parts are compared, both parts selected.
#[test]
fn complex_kernels() -> Result<()> {
    let rows = rows();
    let n = rows.len();
    let zs: Vec<Complex<f64>> = rows
        .concat()
        .iter()
        .enumerate()
        .map(|(i, &x)| Complex::new(x, i as f64 - 100.5))
        .collect();
    for fast_complex in [true, false] {
        for (name, variant) in variants() {
            let mut c = config(true, variant);
            c.set_fast_complex(fast_complex);
            let selects = SHAPES.map(|s| (select(s), s[0], s[2], s[3], "Select"));
            let pairs = ["Min", "Max"]
                .iter()
                .flat_map(|op| PAIRS.map(|p| (bi(op, p), p[0], p[1], p[2], *op)));
            for (ins, dst, t, f, op) in selects.into_iter().chain(pairs) {
                let check = |what: &str, i: usize, got: &[Complex<f64>]| {
                    let z = &zs[4 * i..4 * i + 4];
                    let first = match op {
                        "Select" => z[0].re < z[1].re,
                        op => takes_s1(op, z[t as usize].re, z[f as usize].re),
                    };
                    let pick = z[if first { t } else { f } as usize];
                    let kept = z[if dst == 2 { 3 } else { 2 }];
                    for (g, w) in got.iter().zip([pick, kept]) {
                        assert_eq!(
                            (g.re.to_bits(), g.im.to_bits()),
                            (w.re.to_bits(), w.im.to_bits()),
                            "{name} fast_complex={fast_complex} {ins} {what} {z:?}: {got:?}"
                        );
                    }
                };
                let zero = Complex::new(0.0, 0.0);
                for ty in [Some("bytecode"), None] {
                    let v = program(&c, ins.clone(), dst, ty)?;
                    let mut app = Application::load_json(&v, &c, 0)?;
                    let mut outs = vec![zero; 2 * n];
                    if ty.is_some() {
                        app.evaluate_matrix(&zs, &mut outs, n);
                    } else {
                        app.prepare_simd();
                        let app = app.seal()?;
                        app.evaluate_matrix(&zs, &mut outs, n);
                        for i in 0..n {
                            let mut out = [zero; 2];
                            app.evaluate(&zs[4 * i..4 * i + 4], &mut out);
                            check("scalar", i, &out);
                        }
                    }
                    (0..n).for_each(|i| check("matrix", i, &outs[2 * i..2 * i + 2]));
                }
            }
        }
    }
    Ok(())
}

/// A program with a `Select` is saved as `.sjb` version 6 and JSON format 3, others as 5 and 2;
/// it loads back, and its f32 kernels compile.
#[test]
fn file_versions() -> Result<()> {
    let c = config(false, |_| {});
    let mut app = Application::load_json(&program(&c, select(SHAPES[1]), 4, None)?, &c, 0)?;
    let mut bytes = Vec::new();
    app.save(&mut bytes)?;
    assert_eq!(bytes[8..16], 6u64.to_le_bytes());
    assert_eq!(Application::sjb_producer(&mut &bytes[..])?.0, 6);
    assert_eq!(app.save_json()?["format_version"], 3);

    let loaded = Application::load(&mut &bytes[..], &c)?;
    assert_eq!(app.to_json()?, loaded.to_json()?);
    let loaded = loaded.seal()?;
    let mut out = [0.0; 2];
    loaded.evaluate(&[1.0, 2.0, 3.0, 4.0], &mut out);
    assert_eq!(out, [3.0, 3.0]);

    app.downgrade_f32(F32Kernel::Scalar)?;
    if !cfg!(target_arch = "riscv64") {
        app.downgrade_f32(F32Kernel::Simd)?;
    }
    for op in ["Min", "Max"] {
        let v = program(&c, bi(op, PAIRS[0]), 4, None)?;
        let app = Application::load_json(&v, &c, 0)?;
        assert_eq!(app.save_json()?["format_version"], 3);
        let mut bytes = Vec::new();
        app.save(&mut bytes)?;
        assert_eq!(bytes[8..16], 6u64.to_le_bytes());
        assert_eq!(
            app.to_json()?,
            Application::load(&mut &bytes[..], &c)?.to_json()?
        );
    }

    let x = var("x");
    let plain = Compiler::with_config(c).compile_params(&[], &[&x * &x], &[x])?;
    let mut bytes = Vec::new();
    plain.save(&mut bytes)?;
    assert_eq!(bytes[8..16], 5u64.to_le_bytes());
    assert_eq!(plain.save_json()?["format_version"], 2);
    Ok(())
}

/// the number of `Select`s and of `IfElse`s in the MIR `app` saves
fn count(app: &Application) -> Result<(usize, usize)> {
    let v = app.save_json()?;
    let code = v["mir"]["code"].as_array().unwrap();
    let n = |k: &str| code.iter().filter(|q| q.get(k).is_some()).count();
    Ok((n("Select"), n("IfElse")))
}

/// how many times the MIR `app` saves names a stack slot
fn stack_accesses(app: &Application) -> Result<usize> {
    let v = app.save_json()?;
    Ok(v["mir"]["code"].to_string().matches("\"Stack\"").count())
}

/// `examples/factorial.py`: a product of 19 selects (n = 2 to 20). Each mask is computed next to its
/// select, in a register, at every `opt_level`. The results are factorials, exactly.
#[test]
fn factorial() -> Result<()> {
    let x = var("x");
    let one = Expr::from(1.0);
    let f = (2..=20).fold(one.clone(), |f, n| {
        let n = Expr::from(n as f64);
        &x.ge(&n).ifelse(&n, &one) * &f
    });
    let xs: Vec<f64> = (0..=20).map(|x| x as f64).collect();
    let want: Vec<f64> = (0..=20)
        .map(|n| (1..=n).map(|k| k as f64).product())
        .collect();

    for (name, variant) in variants() {
        let c = config(false, variant);
        let mut outs = vec![0.0; xs.len()];

        let mut app = Compiler::with_config(c.clone()).compile_params(
            &[],
            std::slice::from_ref(&f),
            std::slice::from_ref(&x),
        )?;
        assert_eq!(count(&app)?, (19, 0), "{name}");
        assert_eq!(stack_accesses(&app)?, 0, "{name}");

        let mut v = app.save_json()?;
        v["program"]["config"]["ty"] = "bytecode".into();
        let mut bytes = Vec::new();
        app.save(&mut bytes)?;
        app.prepare_simd();
        for app in [app.seal()?, Application::load(&mut &bytes[..], &c)?.seal()?] {
            app.evaluate_matrix(&xs, &mut outs, xs.len());
            assert_eq!(outs, want, "{name}");
            for (x, w) in xs.iter().zip(&want) {
                let mut out = [0.0];
                app.evaluate(&[*x], &mut out);
                assert_eq!(out[0], *w, "{name}");
            }
        }

        let app = Application::load_json(&v, &c, 0)?;
        app.evaluate_matrix(&xs, &mut outs, xs.len());
        assert_eq!(outs, want, "{name} bytecode");
    }
    Ok(())
}

/// An operation of `Random`: its operands are earlier values
#[derive(Clone, Copy)]
enum Op {
    Add,
    Sub,
    Half,
    Heaviside,
    Min,
    Max,
    Sign,
    Ge,
    Lt,
}

const OPS: [Op; 9] = [
    Op::Add,
    Op::Sub,
    Op::Half,
    Op::Heaviside,
    Op::Min,
    Op::Max,
    Op::Sign,
    Op::Ge,
    Op::Lt,
];

type C = Complex<f64>;

impl Op {
    fn expr(self, a: &Expr, b: &Expr, t: &Expr, f: &Expr) -> Expr {
        match self {
            Op::Add => a + b,
            Op::Sub => a - b,
            Op::Half => a * &Expr::from(0.5),
            Op::Heaviside => Expr::binary("heaviside", a, b),
            Op::Min => a.min(b),
            Op::Max => a.max(b),
            Op::Sign => a.sign(),
            Op::Ge => a.ge(b).ifelse(t, f),
            Op::Lt => a.lt(b).ifelse(t, f),
        }
    }

    /// the value, computed here: exact for the inputs of the test
    fn eval(self, a: C, b: C, t: C, f: C) -> C {
        let real = |x: f64| C::new(x, 0.0);
        let pick = |c: bool, t: C, f: C| if c { t } else { f };
        match self {
            Op::Add => a + b,
            Op::Sub => a - b,
            Op::Half => C::new(a.re * 0.5, a.im * 0.5),
            Op::Heaviside if a == real(0.0) => b,
            Op::Heaviside => pick(a.re >= 0.0, real(1.0), real(0.0)),
            Op::Min => pick(a.re < b.re, a, b),
            Op::Max => pick(a.re > b.re, a, b),
            Op::Sign if a.re == 0.0 => real(0.0),
            Op::Sign => real(a.re.signum()),
            Op::Ge => pick(a.re >= b.re, t, f),
            Op::Lt => pick(a.re < b.re, t, f),
        }
    }
}

struct Rng(u64);

impl Rng {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % n as u64) as usize
    }
}

/// the values of `outs` at the rows of `zs`, by the SIMD kernel and then row by row
fn evaluate(c: &Config, outs: &[Expr], xs: &[Expr], zs: &[C]) -> Result<Vec<C>> {
    let app = Compiler::with_config(c.clone()).compile_params(&[], outs, xs)?;
    run(app, c, outs.len(), xs.len(), zs)
}

/// `evaluate` for a compiled program of `k` outputs and `m` inputs
fn run(mut app: Application, c: &Config, k: usize, m: usize, zs: &[C]) -> Result<Vec<C>> {
    app.prepare_simd();
    let app = app.seal()?;
    let n = zs.len() / m;
    if c.is_complex() {
        let mut o = vec![C::new(f64::NAN, f64::NAN); 2 * k * n];
        app.evaluate_matrix(zs, &mut o[..k * n], n);
        for i in 0..n {
            app.evaluate(&zs[m * i..m * i + m], &mut o[k * (n + i)..k * (n + i + 1)]);
        }
        Ok(o)
    } else {
        let row: Vec<f64> = zs.iter().map(|z| z.re).collect();
        let mut o = vec![f64::NAN; 2 * k * n];
        app.evaluate_matrix(&row, &mut o[..k * n], n);
        for i in 0..n {
            app.evaluate(&row[m * i..m * i + m], &mut o[k * (n + i)..k * (n + i + 1)]);
        }
        Ok(o.iter().map(|x| C::new(*x, 0.0)).collect())
    }
}

/// `app`'s program as symjit before 2.31.2 wrote it: every `Select` an `IfElse` whose condition is
/// saved to a stack slot of its own
fn with_if_else(app: &Application) -> Result<(Value, usize)> {
    let mut v = app.save_json()?;
    let mut slot = v["program"]["builder"]["count_stack"].as_u64().unwrap();
    slot += slot % 2; // complex slots are pairs
    let mut code = Vec::new();
    let mut n = 0;
    for q in v["mir"]["code"].as_array().unwrap() {
        if let Some(s) = q.get("Select") {
            let loc = json!({ "Stack": slot });
            code.push(json!({"Save": {"src": s["cond"], "loc": loc}}));
            code.push(
                json!({"IfElse": {"dst": s["dst"], "true_val": s["true_val"],
                "false_val": s["false_val"], "cond": loc}}),
            );
            slot += 2;
            n += 1;
        } else {
            code.push(q.clone());
        }
    }
    v["mir"]["code"] = code.into();
    v["program"]["builder"]["count_stack"] = slot.into();
    Ok((v, n))
}

fn all_variants() -> Vec<Variant> {
    let mut v = variants();
    let more: [Variant; 5] = [
        ("compress", |c| {
            c.set_compress(true);
            c.set_opt_level(3)
        }),
        ("compress opt2", |c| c.set_compress(true)),
        ("no cse", |c| c.set_cse(false)),
        ("no cse opt3", |c| {
            c.set_cse(false);
            c.set_opt_level(3)
        }),
        ("simd512 dag", |c| {
            c.enable_simd512(true);
            c.set_dag(true)
        }),
    ];
    v.extend(more);
    v
}

/// Random programs of selects (nested, their conditions and values shared) against `Op::eval`,
/// real and complex, with every register pass, in registers and compressed; and the same programs
/// with the `IfElse` of older files. (The sign of a zero
/// is not compared: fused operations and complex products may change it.)
#[test]
fn random_selects() -> Result<()> {
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let mut if_elses = 0;
    for round in 0..30 {
        let xs = ["x", "y", "z", "t"].map(var);
        let mut e: Vec<Expr> = xs.to_vec();
        let mut steps: Vec<(Op, [usize; 4])> = Vec::new();
        for _ in 0..6 + rng.below(12) {
            let n = e.len();
            let a = [(); 4].map(|_| n - 1 - rng.below(n.min(9)));
            let op = OPS[rng.below(OPS.len())];
            e.push(op.expr(&e[a[0]], &e[a[1]], &e[a[2]], &e[a[3]]));
            steps.push((op, a));
        }
        let last = e.len() - 1;
        let outs = [e[last].clone(), e[last - 1].clone(), &e[7] + &e[8]];
        let n = 21;
        for (complex, fast_complex) in [(false, false), (true, false), (true, true)] {
            // a complex sign is z / |z|: not exact
            if complex && steps.iter().any(|(op, _)| matches!(op, Op::Sign)) {
                continue;
            }
            // -3 to 3 in halves: ties and zeros
            let mut real = || rng.below(13) as f64 / 2.0 - 3.0;
            let zs: Vec<C> = (0..4 * n)
                .map(|_| C::new(real(), if complex { real() } else { 0.0 }))
                .collect();
            let mut want = Vec::new();
            for row in zs.chunks(4) {
                let mut v = row.to_vec();
                for (op, a) in &steps {
                    v.push(op.eval(v[a[0]], v[a[1]], v[a[2]], v[a[3]]));
                }
                want.extend([v[last], v[last - 1], v[7] + v[8]]);
            }
            for (name, variant) in all_variants() {
                let mut c = config(complex, variant);
                c.set_fast_complex(fast_complex);
                let app = Compiler::with_config(c.clone()).compile_params(&[], &outs, &xs)?;
                let (v, n) = with_if_else(&app)?;
                let old = Application::load_json(&v, &c, 0)?;
                if_elses += n;
                assert_eq!(count(&app)?, (n, 0));
                for (app, what) in [(app, "Select"), (old, "IfElse")] {
                    // a funclet's stack is its own: no slots to add
                    if what == "IfElse" && c.compress() {
                        continue;
                    }
                    for (i, g) in run(app, &c, 3, 4, &zs)?.iter().enumerate() {
                        let w = want[i % want.len()];
                        assert_eq!(
                            *g, w,
                            "round {round} {name} {what} {complex} {fast_complex} {i}"
                        );
                    }
                }
            }
        }
    }
    assert!(if_elses > 1000, "{if_elses}");
    Ok(())
}

/// Full ternary trees of selects, whose three children need the same number of registers: far more
/// than there are (two more at each level), so `Block::trim` must split them.
#[test]
fn more_registers_than_there_are() -> Result<()> {
    fn tree(xs: &[Expr], z: &[C], depth: usize, k: &mut usize) -> (Expr, C) {
        *k += 1;
        if depth == 0 {
            let i = (*k * 7 + *k / 5) % xs.len();
            let j = (*k * 3 + 1) % xs.len();
            return (Op::Sub.expr(&xs[i], &xs[j], &xs[0], &xs[0]), z[i] - z[j]);
        }
        let (a, va) = tree(xs, z, depth - 1, k);
        let (t, vt) = tree(xs, z, depth - 1, k);
        let (f, vf) = tree(xs, z, depth - 1, k);
        let op = if *k % 2 == 0 { Op::Ge } else { Op::Lt };
        let b = z[*k % xs.len()];
        (
            op.expr(&a, &xs[*k % xs.len()], &t, &f),
            op.eval(va, b, vt, vf),
        )
    }

    let xs = ["x", "y", "z", "t"].map(var);
    let z = [1.5, -2.0, 0.5, 3.0].map(|x| C::new(x, 0.0));
    let zs: Vec<C> = z.repeat(9);
    let (e, want) = tree(&xs, &z, 7, &mut 0);
    for (complex, fast_complex) in [(false, false), (true, false), (true, true)] {
        for (name, variant) in all_variants() {
            let mut c = config(complex, variant);
            c.set_fast_complex(fast_complex);
            for g in evaluate(&c, std::slice::from_ref(&e), &xs, &zs)? {
                assert_eq!(g, want, "{name} {complex} {fast_complex}");
            }
        }
    }
    Ok(())
}

/// `sign`, `heaviside`, complex `min`/`max` read an operand more than once: it is computed once
/// (`Block::share`), so the code grows linearly with the nesting, not exponentially.
#[test]
fn nested_operands_do_not_multiply() -> Result<()> {
    let (x, y) = (var("x"), var("y"));
    for complex in [false, true] {
        for cse in [false, true] {
            for op in [Op::Sign, Op::Heaviside, Op::Min, Op::Max] {
                let size = |depth: usize| -> Result<usize> {
                    let mut c = config(complex, |_| {});
                    c.set_cse(cse);
                    let e = (0..depth).fold(x.clone(), |e, i| {
                        let a = &(&e * &y) - &Expr::from(i as f64);
                        &op.expr(&a, &x, &x, &x) + &x
                    });
                    let xs = [x.clone(), y.clone()];
                    let app = Compiler::with_config(c).compile_params(&[], &[e], &xs)?;
                    Ok(app.save_json()?["mir"]["code"].as_array().unwrap().len())
                };
                let (a, b, d) = (size(50)?, size(100)?, size(200)?);
                assert!(
                    d - b < 3 * (b - a),
                    "complex={complex} cse={cse}: {a} {b} {d}"
                );
            }
        }
    }
    Ok(())
}

/// Equal selects are one common subexpression, conditions included; selects of the same shape are
/// one funclet in compress mode.
#[test]
fn shared_selects() -> Result<()> {
    let xs = ["x", "y", "z", "t"].map(var);
    let [x, y, z, t] = &xs;
    let s = || x.lt(y).ifelse(&(x * z), &(y + t));
    let outs = [&s() * x, &s() - y, &s() + z];
    let other = [&s() * x, &x.lt(z).ifelse(&(x * z), &(y + t)) - y];
    let compile = |outs: &[Expr], cse: bool, compress: bool| {
        let mut c = config(false, |_| {});
        c.set_cse(cse);
        c.set_compress(compress);
        Compiler::with_config(c).compile_params(&[], outs, &xs)
    };
    assert_eq!(count(&compile(&outs, true, false)?)?, (1, 0));
    assert_eq!(count(&compile(&outs, false, false)?)?, (3, 0));
    // another condition: another select
    assert_eq!(count(&compile(&other, true, false)?)?, (2, 0));

    let same = [(x, y), (y, z), (z, t), (t, x)].map(|(a, b)| a.lt(b).ifelse(&(a * b), &(a + b)));
    assert_eq!(count(&compile(&same, true, false)?)?, (4, 0));
    assert_eq!(count(&compile(&same, true, true)?)?, (1, 0));
    Ok(())
}

/// pacrunner's `_hypot` (glibc's algorithm, its branches as selects) as one tree, every value read
/// several times: without sharing through selects it was 2272 instructions with 290 selects (2.31.1).
#[test]
fn hypot_of_selects_is_shared() -> Result<()> {
    let k = |x: f64| Expr::from(x);
    let (a, b) = (var("x"), var("y"));
    let (ax, ay) = (a.abs(), b.abs());
    let hi = ax.lt(&ay).ifelse(&ay, &ax);
    let lo = ax.lt(&ay).ifelse(&ax, &ay);
    let small = lo
        .lt(&k(2f64.powi(-500)))
        .ifelse(&k(2f64.powi(600)), &k(1.0));
    let m = hi
        .gt(&k(2f64.powi(511)))
        .ifelse(&k(2f64.powi(-600)), &small);
    let (x, y) = (&hi * &m, &lo * &m);
    let h = (&(&x * &x) + &(&y * &y)).sqrt();
    let (d1, d2) = (&h - &y, &h - &x);
    let t1 = &(&x * &(&(&k(2.0) * &d1) - &x)) + &(&(&d1 - &(&k(2.0) * &(&x - &y))) * &d1);
    let t2 = &(&(&k(2.0) * &d2) * &(&x - &(&k(2.0) * &y)))
        + &(&(&(&(&k(4.0) * &d2) - &y) * &y) + &(&d2 * &d2));
    let q = &h - &(&h.le(&(&k(2.0) * &y)).ifelse(&t1, &t2) / &(&k(2.0) * &h));
    let e = (&lo * &k(2f64.powi(54)))
        .le(&hi)
        .ifelse(&(&hi + &lo), &(&q / &m));

    let c = config(false, |_| {});
    let app = Compiler::with_config(c).compile_params(&[], &[e], &[a, b])?;
    assert_eq!(count(&app)?, (6, 0));
    let n = app.save_json()?["mir"]["code"].as_array().unwrap().len();
    assert!(n < 120, "{n}");
    let app = app.seal()?;
    for (x, y, h) in [
        (3.0, -4.0, 5.0),
        (-5e300, 12e300, 13e300),
        (0.0, -2.5, 2.5),
        (1e200, 1.0, 1e200),
    ] {
        let mut out = [0.0];
        app.evaluate(&[x, y], &mut out);
        assert!((out[0] - h).abs() <= h * 1e-15, "{x} {y}: {}", out[0]);
    }
    Ok(())
}
