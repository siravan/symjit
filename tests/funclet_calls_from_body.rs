//! Funclet calls from the main body of a compressed kernel. On aarch64 they are a bare `bl`
//! (`Generator::call_funclet_from_body`: the prologue saved the link register), while calls from
//! funclets keep saving it (`call_funclet`), and so do the calls of complexify's `@complex_root`
//! helper. Here the funclets take a complex `sqrt`, i.e. call `@complex_root` in complexified
//! kernels (`fast_complex = false`); the compressed kernels must agree with the uncompressed ones.
mod common;
use common::base_config;

use anyhow::Result;
use num_complex::Complex;
use symjit::{Applet, Application, Composer, Config, Slot, Translator};

const PARAMS: usize = 4;
const OUTS: usize = 8;

/// out_k = sqrt(p_k p_(k+1) + p_(k+2)) × p_(k+3) + sqrt(p_(k+1) - p_k) (indices mod 4)
fn program(config: Config) -> Result<Application> {
    let mut ev = Translator::new(config);
    ev.set_num_params(PARAMS);
    let minus_one = ev.append_constant(Complex::new(-1.0, 0.0))?;
    let p = |k: usize| Slot::Param(k % PARAMS);
    let mut t = 0;
    let mut temp = || {
        t += 1;
        Slot::Temp(t - 1)
    };
    for k in 0..OUTS {
        let (a, b, c, d, e, f, g) = (temp(), temp(), temp(), temp(), temp(), temp(), temp());
        ev.append_mul(&a, &[p(k), p(k + 1)], 0)?;
        ev.append_add(&b, &[a, p(k + 2)], 0)?;
        ev.append_fun(&c, "root", &[b], false)?;
        ev.append_mul(&d, &[c, p(k + 3)], 0)?;
        ev.append_mul(&e, &[Slot::Const(minus_one), p(k)], 0)?;
        ev.append_add(&f, &[p(k + 1), e], 0)?;
        ev.append_fun(&g, "root", &[f], false)?;
        ev.append_add(&Slot::Out(k), &[d, g], 0)?;
    }
    ev.compile()
}

fn kernel(config: Config) -> Result<Applet> {
    program(config)?.seal()
}

fn points() -> Vec<[Complex<f64>; PARAMS]> {
    (0..11)
        .map(|k| {
            let k = k as f64;
            [
                Complex::new(0.5 + 0.25 * k, -1.0 + 0.5 * k),
                Complex::new(2.0 - 0.125 * k, 0.75),
                Complex::new(-1.5 + 0.375 * k, 1.0 - 0.25 * k),
                Complex::new(0.25 * k, -0.5),
            ]
        })
        .collect()
}

fn evaluate(app: &Applet) -> Vec<Complex<f64>> {
    let pts = points();
    let mut got = Vec::new();
    for p in pts.iter() {
        let mut outs = [Complex::default(); OUTS];
        app.evaluate(p, &mut outs);
        got.extend(outs);
    }
    let args: Vec<Complex<f64>> = pts.iter().flatten().copied().collect();
    let mut outs = vec![Complex::default(); OUTS * pts.len()];
    app.evaluate_matrix(&args, &mut outs, pts.len());
    got.extend(outs);
    got
}

#[test]
fn funclets_calling_complex_root_agree_with_plain_kernels() -> Result<()> {
    for fast_complex in [false, true] {
        for opt_level in [1, 2] {
            for simd in [false, true] {
                let config = |compress: bool, ultra: bool| {
                    let mut config = base_config();
                    config.set_complex(true);
                    config.set_fast_complex(fast_complex);
                    config.set_opt_level(opt_level);
                    config.set_simd(simd);
                    config.set_compress(compress);
                    config.set_ultra(ultra);
                    config
                };
                let want = evaluate(&kernel(config(false, false))?);
                for ultra in [false, true] {
                    let opts = format!(
                        "fast_complex = {fast_complex}, opt_level = {opt_level}, simd = {simd}, ultra = {ultra}"
                    );
                    let got = evaluate(&kernel(config(true, ultra))?);
                    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
                        assert!(
                            (g - w).norm() <= 1e-12 * w.norm().max(1.0),
                            "{opts}: output {i}: {g} != {w}"
                        );
                    }
                }
            }
        }
    }
    Ok(())
}

/// the test above is about something only if the compressed program has funclet calls in its main
/// body and a funclet that takes a root (calls `@complex_root` once complexified)
#[test]
fn a_funclet_takes_a_root() -> Result<()> {
    let mut config = base_config();
    config.set_complex(true);
    config.set_opt_level(1);
    config.set_compress(true);
    let j: serde_json::Value = serde_json::from_str(&program(config)?.to_json()?)?;
    let code = j["mir"]["code"].as_array().unwrap();
    let first = code
        .iter()
        .position(|q| q.get("Label").is_some())
        .expect("a funclet");
    let is_root = |q: &serde_json::Value| q["Uni"]["op"] == "Root";
    assert!(code[..first].iter().any(|q| q.get("Call").is_some()));
    assert!(code[first..].iter().any(is_root));
    Ok(())
}
