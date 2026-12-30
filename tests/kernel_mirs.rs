//! `promote` (which opt_level 3 sets): the MIR every kernel shares, and the one saved, is portable
//! (sized for 16 registers on every target); kernels with more registers get copies bridged with
//! theirs at run time (`Builder::prepare_kernel_mirs`, on compile and load alike): the wide MIR
//! (x86-64 the AVX-512 kernel's, 30 registers; AArch64 and RISC-V every kernel's, 27) and the
//! fast-complex scalar kernel's.
mod common;
use common::base_config;

use anyhow::Result;
use symjit::backend::MirKind;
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

    let mut app2 = Compiler::with_config(config(2))
        .compile(&[x.clone(), y.clone()], std::slice::from_ref(&f))?;
    assert!(
        !app2.mirs.contains(MirKind::Wide),
        "opt_level 2 is portable"
    );

    let mut app = Compiler::with_config(config(3))
        .compile(&[x.clone(), y.clone()], std::slice::from_ref(&f))?;
    let k = app
        .mirs
        .get(MirKind::Wide)
        .expect("the AVX-512 kernel's MIR");
    let m = k.max_gen().unwrap_or(0);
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
    assert!(loaded.mirs.contains(MirKind::Wide));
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
        std::slice::from_ref(&f),
        &[x.clone(), y.clone()],
    )?;
    assert!(
        !app2.mirs.contains(MirKind::FastComplex),
        "opt_level 2 is portable"
    );

    let app = Compiler::with_config(config(3)).compile_params(
        &[],
        std::slice::from_ref(&f),
        &[x.clone(), y.clone()],
    )?;
    let k = app
        .mirs
        .get(MirKind::FastComplex)
        .expect("the fast-complex kernel's MIR");
    let m = k.max_gen().unwrap_or(0) as usize;
    assert!(m >= common, "the fast-complex MIR uses Gen({m}) at most");
    assert!(
        app.mirs
            .get(MirKind::Original)
            .unwrap()
            .max_gen()
            .unwrap_or(0)
            < common as u8,
        "the common MIR"
    );

    // the same values as opt_level 2 and as the complexified (bytecode) MIR, bit for bit
    let loaded = Application::from_json(&app.to_json()?, &config(3))?;
    assert!(
        loaded.mirs.contains(MirKind::FastComplex),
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

/// the MIR of `app` as `save` writes it
fn saved_mir(app: &Application) -> Result<serde_json::Value> {
    let v: serde_json::Value = serde_json::from_str(&app.to_json()?)?;
    Ok(v["mir"].clone())
}

/// `promote` is an option of its own: opt_level 2 with it is opt_level 3, and the shared MIR is
/// the same on every target (sized for 16 registers); at opt_level 0 it allocates registers alone
#[test]
fn promote_is_an_option_and_portable() -> Result<()> {
    let (x, y) = (var("x"), var("y"));
    let f = pressure(&x, &y, 40);
    let config = |opt: u8, promote: bool| -> Config {
        let mut c = base_config();
        c.set_opt_level(opt);
        c.set_promote(promote);
        c
    };
    assert!(!config(2, false).promote() && config(2, true).promote() && config(3, false).promote());

    let compile = |c: Config| {
        Compiler::with_config(c).compile(&[x.clone(), y.clone()], std::slice::from_ref(&f))
    };
    let a = compile(config(2, true))?;
    let mut b = compile(config(3, false))?;
    assert_eq!(
        saved_mir(&a)?,
        saved_mir(&b)?,
        "opt_level 2 + promote = opt_level 3"
    );
    let m = a.bytecode.mir.max_gen().unwrap_or(0);
    assert!(
        m < 14 && m > 8,
        "the shared MIR: Gen({m}) at most, on every target"
    );
    assert_eq!(
        a.mirs.contains(MirKind::Wide),
        config(2, true).wants_wide_mir()
    );
    if cfg!(any(target_arch = "aarch64", target_arch = "riscv64")) {
        let w = a
            .mirs
            .get(MirKind::Wide)
            .expect("every kernel's MIR")
            .max_gen()
            .unwrap_or(0);
        assert!(w >= 14, "the wide MIR: Gen({w}) at most");
    }

    // the option travels with the application
    let text = a.to_json()?;
    assert!(
        text.contains("\"promote\":true"),
        "promote in the saved options"
    );
    let loaded = Application::from_json(&text, &config(2, false))?;
    assert!(loaded.config.promote());
    assert_eq!(saved_mir(&loaded)?, saved_mir(&a)?);

    // and in `ty`, as Python passes it
    let c = Config::from_name("native;promote=true", 0)?;
    assert!(c.promote() && c.opt_level() == 0);

    // opt_level 0: no greedy allocator, the bridge alone
    let z0 = compile(config(0, false))?;
    let z = compile(config(0, true))?;
    assert!(z.bytecode.mir.max_gen().unwrap_or(0) > z0.bytecode.mir.max_gen().unwrap_or(0));

    let (xs, ys) = ([0.3, -1.25, 2.5], [1.5, 0.75, -0.4]);
    let (mut a, mut z, mut z0) = (a, z, z0);
    for i in 0..3 {
        let want = z0.call(&[xs[i], ys[i]])[0];
        assert_eq!(
            z.call(&[xs[i], ys[i]])[0].to_bits(),
            want.to_bits(),
            "opt 0 + promote, point {i}"
        );
        let want = b.call(&[xs[i], ys[i]])[0];
        assert_eq!(
            a.call(&[xs[i], ys[i]])[0].to_bits(),
            want.to_bits(),
            "point {i}"
        );
    }
    Ok(())
}

/// a kernel MIR as text: its instructions and its stack
fn kernel_text(mir: &symjit::backend::Mir) -> String {
    let code: Vec<String> = mir.code.iter().map(|q| format!("{q:?}")).collect();
    format!("stack {:?}\n{}", mir.count_stack, code.join("\n"))
}

/// Compiling and loading prepare the kernels' MIRs in one place (`Builder::prepare_kernel_mirs`):
/// an application loaded back from its file has the kernel MIRs it had when compiled (the wide and
/// fast-complex copies, compacted alike) and saves the same file.
#[test]
fn loaded_kernel_mirs_are_the_compiled_ones() -> Result<()> {
    let (x, y) = (var("x"), var("y"));
    let f = pressure(&x, &y, 40);
    for complex in [false, true] {
        let mut c = base_config();
        c.set_opt_level(3);
        c.set_compact(true);
        c.set_simd(true);
        c.enable_simd512(true);
        c.set_complex(complex);
        c.set_symbolica(false);
        let app = Compiler::with_config(c.clone())
            .compile(&[x.clone(), y.clone()], std::slice::from_ref(&f))?;
        let loaded = Application::from_json(&app.to_json()?, &c)?;
        let what = if complex { "complex" } else { "real" };
        assert_eq!(
            saved_mir(&loaded)?,
            saved_mir(&app)?,
            "{what}: the saved MIR"
        );
        let wide = |a: &Application| a.mirs.get(MirKind::Wide).map(kernel_text);
        let fast = |a: &Application| a.mirs.get(MirKind::FastComplex).map(kernel_text);
        assert_eq!(wide(&loaded), wide(&app), "{what}: the wide MIR");
        assert_eq!(fast(&loaded), fast(&app), "{what}: the fast-complex MIR");
    }
    Ok(())
}

/// `dag` with `fastmath` fuses every product of a sum, whatever is computed in between, for every
/// kernel alike (the points of the SIMD kernel, the rest of the scalar one) and in a loaded
/// application; from `opt_level` 1, as the peephole optimizer.
#[test]
fn dag_fuses_sums_of_products() -> Result<()> {
    let (x, y) = (var("x"), var("y"));
    let c = [0.1, 0.7, 1.3, 1.9, 2.3, 2.9, 3.1, 3.7];
    let p: Vec<Expr> = (0..4)
        .map(|i| &(&x + &symjit::double(c[2 * i])) * &(&y + &symjit::double(c[2 * i + 1])))
        .collect();
    let f = &(&(&p[0] - &p[1]) - &p[2]) + &p[3];
    let xs: Vec<f64> = (0..11).map(|i| 0.37 + 0.61 * i as f64).collect();
    let ys: Vec<f64> = (0..11).map(|i| 1.41 - 0.23 * i as f64).collect();
    let expected = |fma: fn(f64, f64, f64) -> f64| -> Vec<f64> {
        let value = |x: f64, y: f64| {
            let s = (x + c[0]) * (y + c[1]);
            let s = fma(-(x + c[2]), y + c[3], s);
            let s = fma(-(x + c[4]), y + c[5], s);
            fma(x + c[6], y + c[7], s)
        };
        xs.iter()
            .zip(ys.iter())
            .map(|(x, y)| value(*x, *y))
            .collect()
    };
    let (fused, plain) = (expected(f64::mul_add), expected(|a, b, c| a * b + c));
    assert_ne!(fused, plain);
    for opt in 0..=3 {
        for simd512 in [false, true] {
            let mut c = base_config();
            c.set_opt_level(opt);
            c.set_fastmath(true);
            c.set_dag(true);
            c.set_simd(true);
            c.enable_simd512(simd512);
            c.set_symbolica(false);
            let mut app = Compiler::with_config(c.clone())
                .compile(&[x.clone(), y.clone()], std::slice::from_ref(&f))?;
            let want = if opt == 0 { &plain } else { &fused };
            let what = format!("opt_level {opt}, simd512 {simd512}");
            assert_eq!(&vectorized(&mut app, &xs, &ys), want, "{what}");
            let mut loaded = Application::from_json(&app.to_json()?, &c)?;
            assert_eq!(&vectorized(&mut loaded, &xs, &ys), want, "{what}, loaded");
        }
    }
    Ok(())
}
