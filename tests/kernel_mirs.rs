//! opt_level 3 is machine dependent: on x86-64 the AVX-512 kernel gets its own MIR, bridged with
//! the 30 registers EVEX encodes (`Builder::optimize_mir`).
mod common;
use common::base_config;

use anyhow::Result;
use symjit::{var, Application, Compiled, Compiler, Config, Expr, Matrix};

/// Many values that live long: `t[i]` is used near the start and again near the end.
fn pressure(x: &Expr, y: &Expr, n: usize) -> Expr {
    let t: Vec<Expr> = (0..n)
        .map(|i| {
            let a = x + &symjit::double(0.5 + i as f64);
            let b = y - &symjit::double(0.25 * i as f64);
            &a * &b
        })
        .collect();
    let mut s = &t[0] * &t[1];
    for i in 1..n {
        s = &(&s * &symjit::double(0.75)) + &(&t[i] * &t[n - 1 - i]);
    }
    s
}

fn vectorized(app: &mut Application, xs: &[f64], ys: &[f64]) -> Vec<f64> {
    let n = xs.len();
    let mut buf: Vec<f64> = xs.iter().chain(ys.iter()).copied().collect();
    let mut out = vec![0.0; n];
    {
        let mut states = Matrix::from_buf(&mut buf, 2, n);
        let mut obs = Matrix::from_buf(&mut out, 1, n);
        app.exec_vectorized(&mut states, &mut obs);
    }
    out
}

#[test]
fn avx512_kernel_has_its_own_mir() -> Result<()> {
    let (x, y) = (var("x"), var("y"));
    let f = pressure(&x, &y, 40);
    let config = |opt: u8| -> Config {
        let mut c = base_config();
        c.set_opt_level(opt);
        c.set_simd(true);
        c.enable_simd512(true);
        // `exec_vectorized` calls the kernels in the sympy convention
        c.set_symbolica(false);
        c
    };
    if !cfg!(target_arch = "x86_64") || !config(3).use_simd512() {
        return Ok(()); // no AVX-512 here
    }

    let mut app2 =
        Compiler::with_config(config(2)).compile(&[x.clone(), y.clone()], &[f.clone()])?;
    assert!(app2.simd512.is_none(), "opt_level 2 is portable");

    let mut app =
        Compiler::with_config(config(3)).compile(&[x.clone(), y.clone()], &[f.clone()])?;
    let k = app.simd512.as_ref().expect("the AVX-512 kernel's MIR");
    let m = k.mir.max_gen().unwrap_or(0);
    assert!(m >= 14, "the AVX-512 MIR uses Gen({m}) at most");
    assert!(
        app.bytecode.mir.max_gen().unwrap_or(0) < 14,
        "the common MIR"
    );

    // the same values as the scalar kernel and as opt_level 2, lane for lane
    let xs: Vec<f64> = (0..13).map(|k| 0.1 + 0.37 * k as f64).collect();
    let ys: Vec<f64> = (0..13).map(|k| -0.6 + 0.21 * k as f64).collect();
    let got = vectorized(&mut app, &xs, &ys);
    assert_eq!(app.compiled_simd.as_ref().map(|c| c.count_lanes()), Some(8));
    let want2 = vectorized(&mut app2, &xs, &ys);
    for i in 0..xs.len() {
        assert_eq!(
            got[i].to_bits(),
            app.call(&[xs[i], ys[i]])[0].to_bits(),
            "point {i}"
        );
        assert_eq!(got[i].to_bits(), want2[i].to_bits(), "point {i}, opt 2");
    }

    // a loaded application makes its AVX-512 MIR again
    let mut loaded = Application::from_json(&app.to_json()?, &config(3))?;
    assert!(loaded.simd512.is_some());
    assert_eq!(vectorized(&mut loaded, &xs, &ys), got);
    Ok(())
}

/// The fast-complex scalar kernel (a complex value per register) gets its own MIR at opt_level 3,
/// bridged with all its generator's registers: x86-64 12 (`Gen(0)` to `Gen(11)`), AArch64 27, not
/// the few (5, 11) the complexified kernels leave for the MIR they share.
#[test]
fn fast_complex_kernel_has_its_own_mir() -> Result<()> {
    use num_complex::Complex;
    let (x, y) = (var("x"), var("y"));
    let f = pressure(&x, &y, 24);
    // x and y are parameters: `Applet::evaluate` is the Symbolica convention (the kernel's memory
    // is `outs`)
    let config = |opt: u8| -> Config {
        let mut c = base_config();
        c.set_opt_level(opt);
        c.set_complex(true);
        c.set_fast_complex(true);
        c
    };
    if !config(3).fast_complex() {
        return Ok(()); // no fast-complex generator here
    }
    let common = config(3).count_scratch() as usize;

    let app2 = Compiler::with_config(config(2)).compile_params(
        &[],
        &[f.clone()],
        &[x.clone(), y.clone()],
    )?;
    assert!(app2.fast_complex.is_none(), "opt_level 2 is portable");

    let app = Compiler::with_config(config(3)).compile_params(
        &[],
        &[f.clone()],
        &[x.clone(), y.clone()],
    )?;
    let k = app
        .fast_complex
        .as_ref()
        .expect("the fast-complex kernel's MIR");
    let m = k.mir.max_gen().unwrap_or(0) as usize;
    assert!(m >= common, "the fast-complex MIR uses Gen({m}) at most");
    assert!(
        app.original.as_ref().unwrap().max_gen().unwrap_or(0) < common as u8,
        "the common MIR"
    );

    // the same values as opt_level 2 and as the complexified (bytecode) MIR, bit for bit
    let loaded = Application::from_json(&app.to_json()?, &config(3))?;
    assert!(
        loaded.fast_complex.is_some(),
        "a loaded application makes it again"
    );
    let (app, app2, loaded) = (app.seal()?, app2.seal()?, loaded.seal()?);
    for i in 0..13 {
        let z = [
            Complex::new(0.1 + 0.37 * i as f64, -0.2 + 0.05 * i as f64),
            Complex::new(-0.6 + 0.21 * i as f64, 0.3 - 0.07 * i as f64),
        ];
        let (mut got, mut want, mut back) = (
            [Complex::default()],
            [Complex::default()],
            [Complex::default()],
        );
        app.evaluate(&z, &mut got);
        app2.evaluate(&z, &mut want);
        loaded.evaluate(&z, &mut back);
        assert_eq!(got[0].re.to_bits(), want[0].re.to_bits(), "point {i}");
        assert_eq!(got[0].im.to_bits(), want[0].im.to_bits(), "point {i}");
        assert_eq!(back[0], got[0], "point {i}, loaded");
    }
    Ok(())
}
