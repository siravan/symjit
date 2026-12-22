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

/// `examples/factorial.py`: a product of 19 selects (n = 2 to 20), whose masks the front end computes
/// all at once and keeps in stack slots. The bridge (`opt_level` 3) gives some of them registers, and
/// `dag` all: it computes each next to its select. The results are factorials, exactly.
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
        let (selects, ifelses) = count(&app)?;
        assert_eq!(selects + ifelses, 19, "{name}");
        match name {
            "dag" => assert_eq!(ifelses, 0),
            "opt3" | "simd512-opt3" => assert!(selects >= 8, "{name}: {selects}"),
            _ => assert_eq!(selects, 0, "{name}"),
        }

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

/// Random programs of selects (nested, their conditions and values shared): the bridge and `dag`
/// give the bits of `opt_level` 2, real and complex, in registers and compressed.
#[test]
fn random_selects() -> Result<()> {
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut below = |n: usize| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed % n as u64) as usize
    };
    let mut selects = 0;
    for round in 0..40 {
        let xs = ["x", "y", "z", "t"].map(var);
        let mut e: Vec<Expr> = xs.to_vec();
        for _ in 0..6 + below(12) {
            let mut pick = || e[e.len() - 1 - below(e.len().min(9))].clone();
            let (a, b, t, f) = (pick(), pick(), pick(), pick());
            e.push(match below(7) {
                0 => &a + &b,
                1 => &a - &b,
                2 => &a * &Expr::from(0.5),
                3 => Expr::binary("heaviside", &a, &b),
                4 => a.min(&b),
                5 => a.ge(&b).ifelse(&t, &f),
                _ => a.lt(&b).ifelse(&t, &f),
            });
        }
        let outs = [
            e[e.len() - 1].clone(),
            e[e.len() - 2].clone(),
            &e[7] + &e[8],
        ];
        let n = 21;
        // -3 to 3 in halves: ties and zeros
        let mut real = |_| below(13) as f64 / 2.0 - 3.0;
        for complex in [false, true] {
            for fast_complex in [false, true] {
                if fast_complex && !complex {
                    continue;
                }
                let width = if complex { 2 } else { 1 };
                let row: Vec<f64> = (0..4 * n * width).map(&mut real).collect();
                let run = |variant: fn(&mut Config)| -> Result<(Vec<u64>, usize)> {
                    let mut c = config(complex, variant);
                    c.set_fast_complex(fast_complex);
                    let mut app = Compiler::with_config(c).compile_params(&[], &outs, &xs)?;
                    let selects = count(&app)?.0;
                    app.prepare_simd();
                    let app = app.seal()?;
                    let mut bits = Vec::new();
                    if complex {
                        let zs: Vec<Complex<f64>> =
                            row.chunks(2).map(|c| Complex::new(c[0], c[1])).collect();
                        let mut o = vec![Complex::new(0.0, 0.0); 3 * n];
                        app.evaluate_matrix(&zs, &mut o, n);
                        for z in zs.chunks(4) {
                            let mut one = [Complex::new(0.0, 0.0); 3];
                            app.evaluate(z, &mut one);
                            o.extend(one);
                        }
                        bits.extend(o.iter().flat_map(|z| [z.re.to_bits(), z.im.to_bits()]));
                    } else {
                        let mut o = vec![0.0; 3 * n];
                        app.evaluate_matrix(&row, &mut o, n);
                        for z in row.chunks(4) {
                            let mut one = [0.0; 3];
                            app.evaluate(z, &mut one);
                            o.extend(one);
                        }
                        bits.extend(o.iter().map(|x| x.to_bits()));
                    }
                    Ok((bits, selects))
                };
                let want = run(|_| {})?.0;
                // without CSE other operations are fused (a complex product's zero signs differ
                // with FCMA): its own reference
                let want_no_cse = run(|c| c.set_cse(false))?.0;
                let others: [(&str, fn(&mut Config)); 6] = [
                    ("opt3", |c| c.set_opt_level(3)),
                    ("dag", |c| c.set_dag(true)),
                    ("compress", |c| {
                        c.set_compress(true);
                        c.set_opt_level(3)
                    }),
                    ("no cse", |c| {
                        c.set_cse(false);
                        c.set_opt_level(3)
                    }),
                    ("simd512", |c| {
                        c.enable_simd512(true);
                        c.set_opt_level(3)
                    }),
                    ("simd512 dag", |c| {
                        c.enable_simd512(true);
                        c.set_dag(true)
                    }),
                ];
                for (name, variant) in others {
                    let (got, s) = run(variant)?;
                    selects += s;
                    let want = if name == "no cse" {
                        &want_no_cse
                    } else {
                        &want
                    };
                    assert_eq!(
                        &got, want,
                        "round {round} {name} complex={complex} fast_complex={fast_complex}"
                    );
                }
            }
        }
    }
    assert!(selects > 1000, "{selects}");
    Ok(())
}
