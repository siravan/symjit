//! Compressed programs with the `ultra` entry: a funclet call whose arguments are all stack slots
//! passes their slot numbers instead of the values. On aarch64 the slot numbers of each call are a
//! table at `@args` after the constant pool (`arm/mod.rs` `ArgTables`, packed four to a word as the
//! registers were): the call passes the table's position in x0, and the funclet's `_ultra` entry
//! loads the table into x0, x1, ... (2.31.1; before, the call packed them into x0-x7 itself with a
//! `movz`/`movk` per argument). Here, on
//! every architecture: the results with `ultra` equal those without it (the same funclets, bit for
//! bit) and the uncompressed ones, for real, complex and fast complex programs, scalar and SIMD
//! kernels, with funclets of up to 40 arguments (past the 32 a call passes in a table), repeated
//! arguments and calls with the same arguments (which share a table).
mod common;
use common::base_config;

use anyhow::Result;
use num_complex::Complex;
use symjit::{Applet, Application, Composer, Config, Slot, Translator};

type C = Complex<f64>;

const NUM_PARAMS: usize = 8;

/// The instructions of the evaluator: per `k`, four sums of `terms` products of two parameters
/// (temps: stack slots), then three sums of `terms` products of those four (funclets whose
/// arguments are all stack slots: the `_ultra` entry), one repeating an argument; each written to
/// an output.
fn build(ev: &mut Translator, n: usize, terms: usize) -> Result<usize> {
    ev.set_num_params(NUM_PARAMS);
    let zero = ev.append_constant(C::new(0.0, 0.0))?;
    let mut t = 0;
    let mut sum = |ev: &mut Translator, ops: &[Slot]| -> Result<usize> {
        let mut prods = Vec::new();
        for pair in ops.chunks(2) {
            ev.append_mul(&Slot::Temp(t), pair, 0)?;
            prods.push(Slot::Temp(t));
            t += 1;
        }
        ev.append_add(&Slot::Temp(t), &prods, 0)?;
        t += 1;
        Ok(t - 1)
    };
    let mut outs = 0;
    for k in 0..n {
        let mut s = Vec::new();
        for j in 0..4 {
            let ops: Vec<Slot> = (0..2 * terms)
                .map(|i| Slot::Param((k + (2 * j + 1) * i + j) % NUM_PARAMS))
                .collect();
            s.push(Slot::Temp(sum(ev, &ops)?));
        }
        let lists = [
            (0..2 * terms).map(|i| s[i % 4]).collect::<Vec<_>>(),
            (0..2 * terms).map(|i| s[3 - i % 4]).collect(),
            // repeats s[0] in each pair
            (0..2 * terms)
                .map(|i| if i % 2 == 0 { s[0] } else { s[1 + i % 3] })
                .collect(),
        ];
        for ops in lists {
            let r = sum(ev, &ops)?;
            ev.append_add(&Slot::Out(outs), &[Slot::Temp(r), Slot::Const(zero)], 0)?;
            outs += 1;
        }
    }
    Ok(outs)
}

fn compile(
    mut config: Config,
    terms: usize,
    compress: bool,
    ultra: bool,
) -> Result<(Application, usize)> {
    config.set_compress(compress);
    config.set_ultra(ultra);
    let mut ev = Translator::new(config);
    let outs = build(&mut ev, 6, terms)?;
    Ok((ev.compile()?, outs))
}

fn points() -> Vec<C> {
    (0..5 * NUM_PARAMS)
        .map(|k| {
            let k = k as f64;
            C::new(0.5 + 0.03 * k, 1.25 - 0.02 * k)
        })
        .collect()
}

/// scalar (`evaluate`, one point at a time) and SIMD (`evaluate_matrix`) results
fn run(app: Application, complex: bool, outs: usize) -> Result<(Vec<C>, Vec<C>)> {
    let app: Applet = app.seal()?;
    let pts = points();
    let n = pts.len() / NUM_PARAMS;
    if complex {
        let mut scalar = Vec::new();
        for p in pts.chunks(NUM_PARAMS) {
            let mut o = vec![C::default(); outs];
            app.evaluate(p, &mut o);
            scalar.extend(o);
        }
        let mut simd = vec![C::default(); outs * n];
        app.evaluate_matrix(&pts, &mut simd, n);
        Ok((scalar, simd))
    } else {
        let re: Vec<f64> = pts.iter().map(|z| z.re).collect();
        let mut scalar = Vec::new();
        for p in re.chunks(NUM_PARAMS) {
            let mut o = vec![0.0; outs];
            app.evaluate(p, &mut o);
            scalar.extend(o.iter().map(|x| C::new(*x, 0.0)));
        }
        let mut simd = vec![0.0; outs * n];
        app.evaluate_matrix(&re, &mut simd, n);
        Ok((scalar, simd.iter().map(|x| C::new(*x, 0.0)).collect()))
    }
}

fn close(a: &[C], b: &[C], what: &str) {
    assert_eq!(a.len(), b.len(), "{what}");
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert!(
            (x - y).norm() <= 1e-12 * y.norm(),
            "{what}: output {i}: {x} against {y}"
        );
    }
}

fn check(kind: &str, complex: bool, fast_complex: bool) -> Result<()> {
    for opt_level in [1, 2] {
        for simd in [false, true] {
            for terms in [1, 2, 5, 20] {
                let what = format!(
                    "{kind}, opt_level {opt_level}, simd {simd}, {} arguments",
                    2 * terms
                );
                let mut config = base_config();
                config.set_complex(complex);
                config.set_fast_complex(fast_complex);
                config.set_opt_level(opt_level);
                config.set_simd(simd);

                let (plain, outs) = compile(config.clone(), terms, false, false)?;
                let (compressed, _) = compile(config.clone(), terms, true, false)?;
                let (mut ultra, _) = compile(config.clone(), terms, true, true)?;

                let listing = ultra.disassemble("scalar", &Default::default())?;
                assert!(listing.contains("_ultra"), "{what}: no _ultra funclet");
                if cfg!(target_arch = "aarch64") {
                    assert!(
                        listing.contains("x26, x0, lsl #3"),
                        "{what}: no slot table read"
                    );
                }

                let (want, want_simd) = run(plain, complex, outs)?;
                let (c, c_simd) = run(compressed, complex, outs)?;
                let (u, u_simd) = run(ultra, complex, outs)?;
                assert_eq!(u, c, "{what}: scalar, ultra against compressed");
                assert_eq!(u_simd, c_simd, "{what}: SIMD, ultra against compressed");
                close(&u, &want, &format!("{what}: scalar"));
                close(&u_simd, &want_simd, &format!("{what}: SIMD"));
            }
        }
    }
    Ok(())
}

#[test]
fn real() -> Result<()> {
    check("real", false, false)
}

#[test]
fn complex() -> Result<()> {
    check("complex", true, false)
}

#[test]
fn fast_complex() -> Result<()> {
    check("fast complex", true, true)
}

/// The f32 twin of a compressed ultra kernel converts the constants but leaves the slot tables
/// (`@args`, after the constants) as they are.
#[test]
#[cfg(target_arch = "aarch64")]
fn f32_kernels_keep_the_slot_tables() -> Result<()> {
    let mut config = base_config();
    config.set_simd(false);
    let (mut app, _) = compile(config, 5, true, true)?;
    let f32_code = app.downgrade_f32(symjit::F32Kernel::Scalar)?;
    let code = app.compiled.as_ref().unwrap();
    let at = code
        .labels()
        .iter()
        .find(|(_, s)| s == "@args")
        .map(|(k, _)| *k)
        .expect("an @args label");
    let f64_code = code.machine_code();
    assert!(at < f64_code.len(), "no slot tables");
    assert_eq!(&f32_code[at..], &f64_code[at..]);
    Ok(())
}
