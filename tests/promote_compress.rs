//! `promote` in compress mode: the bridge allocates the main body and each funclet on its own,
//! and lowers a funclet's `SaveArgs` to moves from its arguments' machine registers (`Reg::Raw`)
//! into its slots or their registers (`BridgeAllocator::lowering`). Symbolica's one-loop
//! evaluator (funclets of up to 32 arguments as a real program, 30 as a complex one: beyond the
//! register arguments, `Config::register_args`), as a real program (its outputs are 0 for real
//! inputs, but a broken kernel gives NaN) and as a complex one (complexified and fast complex),
//! with and without SIMD kernels and `ultra`: the compressed kernels must be compiled (not left
//! to the bytecode, which cannot run compressed programs) and agree with the uncompressed ones.
mod common;
use common::base_config;

use anyhow::Result;
use num_complex::Complex;
use symjit::{Application, Compiler, Config, Storage};

fn application(config: Config) -> Result<Application> {
    let text = std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/examples/symbolica/1loop_instructions_2.txt"
    ))?;
    let mut app = Compiler::with_config(config).translate(text, 1)?;
    app.prepare_simd();
    Ok(app)
}

/// the outputs of 9 points, one at a time and through `evaluate_matrix`
fn evaluate(app: &Application, complex: bool) -> Vec<Complex<f64>> {
    let n = 9;
    let params = app.count_params / if complex { 2 } else { 1 };
    let outs_per = 1;
    let z = |k: usize, i: usize| {
        Complex::new(
            0.5 + ((7 * i + 3 * k) % 11) as f64 / 10.0,
            0.5 + ((5 * i + k) % 13) as f64 / 12.0,
        )
    };
    let mut got = Vec::new();
    if complex {
        let args: Vec<Complex<f64>> = (0..n)
            .flat_map(|k| (0..params).map(move |i| z(k, i)))
            .collect();
        for p in args.chunks(params) {
            let mut outs = vec![Complex::default(); outs_per];
            app.as_applet().evaluate(p, &mut outs);
            got.extend(outs);
        }
        let mut outs = vec![Complex::default(); outs_per * n];
        app.as_applet().evaluate_matrix(&args, &mut outs, n);
        got.extend(outs);
    } else {
        let args: Vec<f64> = (0..n)
            .flat_map(|k| (0..params).map(move |i| z(k, i).re))
            .collect();
        for p in args.chunks(params) {
            let mut outs = vec![0.0; outs_per];
            app.as_applet().evaluate(p, &mut outs);
            got.extend(outs.iter().map(|&x| Complex::new(x, 0.0)));
        }
        let mut outs = vec![0.0; outs_per * n];
        app.as_applet().evaluate_matrix(&args, &mut outs, n);
        got.extend(outs.iter().map(|&x| Complex::new(x, 0.0)));
    }
    got
}

/// `got` equals `want` (some inputs give NaN as a real program, in the uncompressed kernel too)
fn agree(got: &[Complex<f64>], want: &[Complex<f64>], opts: &str) {
    assert_eq!(got.len(), want.len());
    let finite = want.iter().filter(|w| w.norm().is_finite()).count();
    assert!(2 * finite > want.len(), "{opts}: mostly NaN");
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        let both_nan = g.norm().is_nan() && w.norm().is_nan();
        assert!(
            both_nan || (g - w).norm() <= 1e-10 * w.norm().max(1.0),
            "{opts}: output {i}: {g} != {w}"
        );
    }
}

#[test]
fn promoted_compressed_kernels_agree() -> Result<()> {
    for (complex, fast_complex) in [(false, false), (true, false), (true, true)] {
        for opt_level in [1, 2] {
            for simd in [false, true] {
                for ultra in [false, true] {
                    let config = |compress: bool| {
                        let mut config = base_config();
                        config.set_complex(complex);
                        config.set_fast_complex(fast_complex);
                        config.set_opt_level(opt_level);
                        config.set_simd(simd);
                        config.set_compress(compress);
                        config.set_promote(compress);
                        config.set_ultra(ultra);
                        config
                    };
                    let opts = format!(
                        "complex = {complex}, fast_complex = {fast_complex}, opt_level = {opt_level}, simd = {simd}, ultra = {ultra}"
                    );
                    let want = evaluate(&application(config(false))?, complex);
                    let app = application(config(true))?;

                    // compiled (not left to the bytecode, which cannot run compressed programs)
                    assert!(
                        app.measure("ker-scalar-size") > 0,
                        "{opts}: no scalar kernel"
                    );
                    if simd && !cfg!(target_arch = "riscv64") {
                        assert!(app.measure("ker-simd-size") > 0, "{opts}: no SIMD kernel");
                    }

                    // the funclets' `SaveArgs` lowered: their arguments read from `Raw` registers
                    let text = app.to_json()?;
                    assert!(text.contains("\"Raw\""), "{opts}: no Raw registers");

                    // funclets of 30 arguments or more, or this test misses the limits
                    let json: serde_json::Value = serde_json::from_str(&app.to_json()?)?;
                    let widest = json["mir"]["code"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .filter_map(|q| q["SaveArgs"]["num_args"].as_u64())
                        .max()
                        .unwrap_or(0);
                    assert!(
                        widest >= 30,
                        "{opts}: the widest funclet has {widest} arguments"
                    );

                    // the arguments beyond the lowered ones: a `SaveArgs` from the first of them
                    let lowered = config(true).register_args(complex) as u64;
                    let from = json["mir"]["code"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .filter_map(|q| q["SaveArgs"]["first"].as_u64())
                        .collect::<Vec<_>>();
                    if widest > lowered {
                        assert!(!from.is_empty(), "{opts}: no SaveArgs from {lowered}");
                    }
                    assert!(from.iter().all(|&k| k == lowered), "{opts}: {from:?}");

                    agree(&evaluate(&app, complex), &want, &opts);

                    // saved and loaded: the same MIR, `Raw` registers and `SaveArgs` from
                    let mut bytes = Vec::new();
                    app.save(&mut bytes)?;
                    let mut loaded = Application::load(&mut &bytes[..], &config(true))?;
                    loaded.prepare_simd();
                    agree(
                        &evaluate(&loaded, complex),
                        &want,
                        &format!("{opts}, loaded"),
                    );
                }
            }
        }
    }
    Ok(())
}

/// A MIR lowered for a target that passes more arguments in registers (AArch64's 32 real ones,
/// loaded on x86-64 with 16) is refused on load: its funclets would read arguments the caller
/// left in their slots from registers.
#[test]
fn raw_beyond_this_target_refused() -> Result<()> {
    let mut config = base_config();
    config.set_compress(true);
    config.set_promote(true);
    let app = application(config.clone())?;
    let text = app.to_json()?;
    assert!(text.contains("{\"Raw\":1}"));
    let n = config.register_args(false);
    let bad = text.replacen("{\"Raw\":1}", &format!("{{\"Raw\":{n}}}"), 1);
    // AArch64 and RISC-V pass 32: `Raw(32)` cannot even be encoded
    let err = format!(
        "{:#}",
        Application::from_json(&bad, &config).err().expect("loaded")
    );
    assert!(err.contains("Raw") || err.contains("ρ"), "{err}");
    Ok(())
}
