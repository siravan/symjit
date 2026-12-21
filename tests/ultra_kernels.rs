//! `ultra` (packed stack slot numbers for funclet calls, compress mode) is used by every x86-64 kernel
//! and by the NEON SIMD kernel, and ignored by the AArch64 scalar and fast-complex generators (and
//! RISC-V), which pass the arguments as in a plain call and leave the funclet's `_ultra` entry empty
//! (2.31.1): on AArch64 a plain argument load is one instruction, as is packing a slot number, so
//! packing saved no code and cost instructions per argument. The MIR is the same either way, so there
//! a scalar kernel compiled with `ultra` must be the one compiled without it; the kernels that use it
//! must change; and the results agree with the uncompressed kernel.
mod common;
use common::base_config;

use anyhow::Result;
use num_complex::Complex;
use symjit::{Application, Composer, Config, Slot, Translator};

const PARAMS: usize = 6;

/// t_k = sin(p_k) (stack slots, so the funclet calls are all-stack, as `ultra` needs), then
/// out_k = t_k t_(k+1) + t_(k+2) (indices mod 6), one funclet called six times
fn application(config: Config) -> Result<Application> {
    let mut ev = Translator::new(config);
    ev.set_num_params(PARAMS);
    let t = |k: usize| Slot::Temp(k % PARAMS);
    for k in 0..PARAMS {
        ev.append_fun(&t(k), "sin", &[Slot::Param(k)], false)?;
    }
    for k in 0..PARAMS {
        let a = Slot::Temp(PARAMS + k);
        ev.append_mul(&a, &[t(k), t(k + 1)], 0)?;
        ev.append_add(&Slot::Out(k), &[a, t(k + 2)], 0)?;
    }
    let mut app = ev.compile()?;
    app.prepare_simd();
    Ok(app)
}

fn point(k: usize) -> Vec<Complex<f64>> {
    (0..PARAMS)
        .map(|i| Complex::new(0.3 * i as f64 - 0.7 + 0.1 * k as f64, 0.2 - 0.15 * i as f64))
        .collect()
}

/// the outputs of `n` points, one at a time and through `evaluate_matrix`
fn evaluate(app: &Application, complex: bool) -> Vec<Complex<f64>> {
    let n = 9;
    let mut got = Vec::new();
    if complex {
        let args: Vec<Complex<f64>> = (0..n).flat_map(point).collect();
        for p in args.chunks(PARAMS) {
            let mut outs = [Complex::default(); PARAMS];
            app.as_applet().evaluate(p, &mut outs);
            got.extend(outs);
        }
        let mut outs = vec![Complex::default(); PARAMS * n];
        app.as_applet().evaluate_matrix(&args, &mut outs, n);
        got.extend(outs);
    } else {
        let args: Vec<f64> = (0..n).flat_map(point).map(|z| z.re).collect();
        for p in args.chunks(PARAMS) {
            let mut outs = [0.0; PARAMS];
            app.as_applet().evaluate(p, &mut outs);
            got.extend(outs.iter().map(|&x| Complex::new(x, 0.0)));
        }
        let mut outs = vec![0.0; PARAMS * n];
        app.as_applet().evaluate_matrix(&args, &mut outs, n);
        got.extend(outs.iter().map(|&x| Complex::new(x, 0.0)));
    }
    got
}

#[test]
fn ultra_changes_the_kernels_that_use_it() -> Result<()> {
    for (complex, fast_complex) in [(false, false), (true, false), (true, true)] {
        for opt_level in [1, 2] {
            for simd in [false, true] {
                let config = |compress: bool, ultra: bool| {
                    let mut config = base_config();
                    config.set_complex(complex);
                    config.set_fast_complex(fast_complex);
                    config.set_opt_level(opt_level);
                    config.set_simd(simd);
                    config.set_compress(compress);
                    config.set_ultra(ultra);
                    config
                };
                let opts = format!(
                    "complex = {complex}, fast_complex = {fast_complex}, opt_level = {opt_level}, simd = {simd}"
                );
                let want = evaluate(&application(config(false, false))?, complex);
                let plain = application(config(true, false))?;
                let ultra = application(config(true, true))?;

                // the MIR has ultra calls, or this test is about nothing
                let json = ultra.to_json()?;
                assert!(json.contains("_ultra\""), "{opts}: no ultra calls");

                // the scalar and fast-complex kernels ignore ultra on AArch64 and RISC-V
                let scalar_ignores_ultra = !cfg!(target_arch = "x86_64");
                if scalar_ignores_ultra {
                    assert_eq!(
                        plain.measure("ker-scalar-size"),
                        ultra.measure("ker-scalar-size"),
                        "{opts}: the scalar kernel changed with ultra"
                    );
                }

                for app in [&plain, &ultra] {
                    let got = evaluate(app, complex);
                    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
                        assert!(
                            (g - w).norm() <= 1e-12 * w.norm().max(1.0),
                            "{opts}: output {i}: {g} != {w}"
                        );
                    }
                }

                // the code itself: the sizes alone can match (NEON's real SIMD kernel here has the
                // same size with ultra, but other code)
                #[cfg(feature = "disasm")]
                {
                    let (mut plain, mut ultra) = (plain, ultra);
                    let code = |app: &mut Application, kernel: &str| {
                        let mut opts = symjit::DisassemblerOptions::default();
                        opts.data = false;
                        app.disassemble(kernel, &opts)
                    };
                    let (p, u) = (code(&mut plain, "scalar")?, code(&mut ultra, "scalar")?);
                    if scalar_ignores_ultra {
                        assert_eq!(p, u, "{opts}: the scalar kernel changed with ultra");
                    } else {
                        assert_ne!(p, u, "{opts}: the scalar kernel does not use ultra");
                    }
                    if simd && plain.measure("ker-simd-size") > 0 {
                        assert_ne!(
                            code(&mut plain, "simd")?,
                            code(&mut ultra, "simd")?,
                            "{opts}: the SIMD kernel does not use ultra"
                        );
                    }
                }
            }
        }
    }
    Ok(())
}
