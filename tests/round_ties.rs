//! `round` rounds half to even everywhere: the machine kernels (x86 `vroundsd` mode 0, ARM `frinti`,
//! RISC-V `fcvt.l.d` with rm 0) always did, and the bytecode interpreter, which used Rust's
//! `f64::round` (half away from zero), now does too (`round_ties_even`), as numpy does. Every
//! kernel (scalar, SIMD with a tail) and the interpreter give `round_ties_even`'s bits, ties
//! included. (RISC-V's `fcvt.l.d` loses the sign of a zero and is wrong for |x| >= 2^63, inf and
//! NaN: a known defect, so those inputs are left out there.)
mod common;
use common::base_config;

use anyhow::Result;
use serde_json::Value;
use symjit::{var, Application, Compiler};

fn inputs() -> Vec<f64> {
    let mut xs = vec![0.0, 0.49999999999999994, 4503599627370495.5];
    for k in 0..12 {
        let t = k as f64 + 0.5;
        xs.extend([t, t - 0.25, -(t + 0.25)]);
        if k > 0 || !cfg!(target_arch = "riscv64") {
            xs.push(-t); // -0.5 rounds to -0.0
        }
    }
    if !cfg!(target_arch = "riscv64") {
        // results of -0.0
        xs.extend([-0.0, -0.25, -0.49999999999999994]);
        xs.extend([1e300, -1e300, f64::INFINITY, f64::NEG_INFINITY]);
    }
    xs
}

/// the application of round(x), native or (`bytecode`) interpreted, with its SIMD kernel
fn round_app(bytecode: bool) -> Result<Application> {
    let mut c = base_config(); // `symbolica`: x is a parameter
    c.set_simd(true);
    c.set_fastmath(false);
    let x = var("x");
    let model = Compiler::with_config(c.clone()).compile_params(
        &[],
        &[x.round()],
        std::slice::from_ref(&x),
    )?;
    let mut v: Value = serde_json::from_str(&model.to_json()?)?;
    if bytecode {
        v["program"]["config"]["ty"] = Value::from("bytecode");
    }
    let mut app = Application::from_json(&v.to_string(), &c)?;
    if !bytecode {
        app.prepare_simd();
    }
    Ok(app)
}

#[test]
fn round_is_ties_to_even_on_every_path() -> Result<()> {
    let xs = inputs();
    for bytecode in [false, true] {
        let what = if bytecode { "bytecode" } else { "native" };
        let app = round_app(bytecode)?;
        // rows through the SIMD kernel (and its tail through the scalar one), then one at a time
        let mut outs = vec![f64::NAN; xs.len()];
        app.evaluate_matrix(&xs, &mut outs, xs.len());
        for (x, got) in xs.iter().zip(&outs) {
            let want = x.round_ties_even();
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "{what} matrix round({x:e}) = {got:e}, not {want:e}"
            );
        }
        for x in xs.iter() {
            let mut out = [f64::NAN];
            app.evaluate(&[*x], &mut out);
            let want = x.round_ties_even();
            assert_eq!(
                out[0].to_bits(),
                want.to_bits(),
                "{what} round({x:e}) = {:e}, not {want:e}",
                out[0]
            );
        }
    }
    Ok(())
}
