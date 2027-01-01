//! The options `inline_math` (the SIMD kernel computes `exp`, `ln`, `sin`, ... itself) and
//! `inline_math_all` (every kernel and the interpreter do, with the same bits). The functions are
//! tested in `rust/libm/tests.rs`; here, the programs that call them: values kept across the calls,
//! funclets of compress mode, arguments out of `sin`'s range, what is saved.
mod common;
use common::base_config;

use anyhow::Result;
use symjit::backend::MirKind;
use symjit::{var, Application, Compiler, Config, Defuns, Expr, Storage};

const NAMES: [&str; 18] = [
    "exp", "ln", "log10", "sin", "cos", "sinh", "cosh", "tanh", "coth", "sech", "csch", "tan",
    "cot", "sec", "csc", "arctan", "arctanh", "erf",
];

fn call(name: &str, x: &Expr) -> Expr {
    match name {
        "exp" => x.exp(),
        "ln" => x.ln(),
        "log10" => x.log10(),
        "sin" => x.sin(),
        "cos" => x.cos(),
        "sinh" => x.sinh(),
        "cosh" => x.cosh(),
        "tanh" => x.tanh(),
        "coth" => x.coth(),
        "sech" => x.sech(),
        "csch" => x.csch(),
        "tan" => x.tan(),
        "cot" => x.cot(),
        "sec" => x.sec(),
        "csc" => x.csc(),
        "arctan" => x.atan(),
        "arctanh" => x.atanh(),
        "erf" => x.erf(),
        _ => unreachable!(),
    }
}

/// Every function, nested calls, and values that live across many calls
fn model() -> (Vec<Expr>, Vec<Expr>) {
    let (x, y) = (var("x"), var("y"));
    // (atanh is NaN beyond 1)
    let call = |n: &str, x: &Expr| match n {
        "arctanh" => call(n, &(x * &Expr::from(0.03))),
        _ => call(n, x),
    };
    let mut outs: Vec<Expr> = NAMES.iter().map(|n| call(n, &x)).collect();
    let xy = &(&x * &y) + &Expr::from(0.25);
    let mut sum = xy.clone();
    for (i, n) in NAMES.iter().enumerate() {
        let arg = &(&y * &Expr::from(0.5 + i as f64)) + &x;
        sum = &(&sum + &(&call(n, &arg) * &xy)) - &x;
    }
    outs.push(sum);
    outs.push((&x.sin().exp() + &y.cos()).sin());
    // shapes that repeat, for compress mode
    let shape = |a: f64| &(&(&x * &Expr::from(a)).sin() * &y.exp()) + &(&y - &Expr::from(a)).cos();
    outs.push(&(&shape(1.5) + &shape(2.5)) * &(&shape(3.5) - &shape(4.5)));
    (vec![x, y], outs)
}

fn compile(c: &Config) -> Result<Application> {
    let (vars, outs) = model();
    Compiler::with_config(c.clone()).compile_params(&[], &outs, &vars)
}

fn config(ty: &str) -> Config {
    let base = base_config();
    let mut c = Config::from_name(ty, base.opt).unwrap();
    c.set_stack_limit(base.stack_limit());
    c.set_simd(true);
    #[cfg(feature = "disasm")]
    c.set_verify(!c.is_bytecode());
    c
}

/// the machine's kernels can inline (not without AVX and FMA)
fn inlines() -> bool {
    !config("native").is_sse()
}

/// rows of (x, y); 8 k + 3 of them, so that every SIMD kernel has a tail
fn rows() -> Vec<f64> {
    let mut v = Vec::new();
    for i in 0..195 {
        let t = i as f64;
        v.push(0.37 + 2.0 * (t * 0.731).sin().abs() + t * 0.01);
        v.push(0.21 + (t * 1.317).cos().abs());
    }
    v
}

fn matrix(mut app: Application, args: &[f64]) -> Result<Vec<f64>> {
    let (n, count) = (args.len() / 2, app.count_obs);
    let mut outs = vec![0.0; n * count];
    if app.config.is_bytecode() {
        app.evaluate_matrix(args, &mut outs, n);
    } else {
        app.prepare_simd();
        assert_eq!(
            app.compiled_simd.is_some(),
            app.config.use_simd() && !cfg!(target_arch = "riscv64")
        );
        app.seal()?.evaluate_matrix(args, &mut outs, n);
    }
    Ok(outs)
}

fn single(app: Application, args: &[f64]) -> Result<Vec<f64>> {
    let count = app.count_obs;
    let app = app.seal()?;
    let mut outs = vec![0.0; args.len() / 2 * count];
    for (x, y) in args.chunks(2).zip(outs.chunks_mut(count)) {
        app.evaluate(x, y);
    }
    Ok(outs)
}

fn assert_bits(got: &[f64], want: &[f64], tag: &str) {
    assert_eq!(got.len(), want.len());
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        let same = g.to_bits() == w.to_bits() || (g.is_nan() && w.is_nan());
        assert!(same, "{tag}, value {i}: {g:e}, not {w:e}");
    }
}

type Variant = (&'static str, fn(&mut Config));

/// without `fastmath`, so that the programs around the functions give the same bits everywhere
const VARIANTS: [Variant; 11] = [
    ("opt0", |c| c.set_opt_level(0)),
    ("opt1", |c| c.set_opt_level(1)),
    ("opt2", |c| c.set_opt_level(2)),
    ("opt3", |c| c.set_opt_level(3)),
    ("dag", |c| c.set_dag(true)),
    ("simd512", |c| c.enable_simd512(true)),
    ("simd512 opt3", |c| {
        c.enable_simd512(true);
        c.set_opt_level(3)
    }),
    ("simd_branch", |c| c.set_simd_branch(true)),
    ("compress", |c| c.set_compress(true)),
    ("compress opt3", |c| {
        c.set_compress(true);
        c.set_opt_level(3)
    }),
    ("coroutines", |c| c.set_coroutines(true)),
];

#[test]
fn every_kernel_has_the_same_bits() -> Result<()> {
    if !inlines() {
        return Ok(());
    }
    let args = rows();
    let mut c = config("bytecode");
    c.set_fastmath(false);
    let library = matrix(compile(&c)?, &args)?;
    c.set_inline_math_all(true);
    let want = matrix(compile(&c)?, &args)?;
    assert_ne!(library, want); // other algorithms, some last bits differ
    for (i, (a, b)) in library.iter().zip(&want).enumerate() {
        assert!(
            (a - b).abs() <= 1e-12 * a.abs().max(1.0),
            "{i}: {a:e} {b:e}"
        );
    }
    for (name, variant) in VARIANTS {
        let mut c = config("native");
        c.set_fastmath(false);
        c.set_inline_math_all(true);
        variant(&mut c);
        assert_bits(
            &matrix(compile(&c)?, &args)?,
            &want,
            &format!("{name} matrix"),
        );
        assert_bits(
            &single(compile(&c)?, &args)?,
            &want,
            &format!("{name} single"),
        );
        c.set_simd(false);
        assert_bits(
            &matrix(compile(&c)?, &args)?,
            &want,
            &format!("{name} scalar"),
        );
        // saved and loaded
        let mut bytes = Vec::new();
        c.set_simd(true);
        compile(&c)?.save(&mut bytes)?;
        let loaded = Application::load(&mut &bytes[..], &c)?;
        assert_bits(&matrix(loaded, &args)?, &want, &format!("{name} loaded"));
    }
    Ok(())
}

/// The fast kernel: one state, one output
#[test]
fn fast_kernel() -> Result<()> {
    if !inlines() {
        return Ok(());
    }
    for name in NAMES {
        let mut c = config("native");
        c.set_symbolica(false);
        c.set_inline_math_all(true);
        let x = var("x");
        let f = call(name, &x);
        let mut app = Compiler::with_config(c.clone()).compile(&[x.clone()], &[f.clone()])?;
        let fast = app.fast_func()?;
        c.set_symbolica(true); // x as a parameter: the scalar kernel
        let scalar =
            Compiler::with_config(c.clone()).compile_params(&[], &[f.clone()], &[x.clone()])?;
        let scalar = scalar.seal()?;
        for k in 1..200 {
            let v = k as f64 * 0.0937;
            let got = match &fast {
                symjit::FastFunc::F1(f, _) => f(v),
                _ => unreachable!(),
            };
            let mut want = [0.0];
            scalar.evaluate(&[v], &mut want);
            assert_eq!(got.to_bits(), want[0].to_bits(), "{name}({v})");
        }
    }
    Ok(())
}

/// `inline_math` changes the SIMD kernel only
#[test]
fn only_the_simd_kernel() -> Result<()> {
    if !inlines() {
        return Ok(());
    }
    let args = rows();
    let mut c = config("native");
    c.set_fastmath(false);
    let plain = single(compile(&c)?, &args)?;
    c.set_inline_math_all(true);
    let all = single(compile(&c)?, &args)?;
    c.set_inline_math_all(false);
    c.set_inline_math(true);
    assert_bits(&single(compile(&c)?, &args)?, &plain, "single points");
    let app = compile(&c)?;
    assert!(!app.mirs.contains(MirKind::MathShared) && !app.mirs.contains(MirKind::MathWide));
    assert_eq!(app.mirs.contains(MirKind::MathSimd), c.use_simd());
    if c.use_simd() {
        // whole blocks of rows (8 lanes at most), without a tail
        let rows = args.len() / 2 / 8 * 8;
        let got = matrix(compile(&c)?, &args[..2 * rows])?;
        assert_bits(&got, &all[..got.len()], "matrix");
    }
    Ok(())
}

/// Large arguments, infinities and NaN of `sin` and `cos` go to the C functions; in a SIMD kernel
/// with lanes of both kinds, the scalar kernel computes the rows (or, with `simd_branch`, the C
/// function all lanes)
#[test]
fn arguments_out_of_range() -> Result<()> {
    if !inlines() {
        return Ok(());
    }
    let x = var("x");
    let outs = [x.sin(), x.cos(), &x.sin() * &x];
    let limit = 1073741824.0; // 2^30
    let large = [
        1e10,
        limit,
        -limit,
        1e300,
        f64::MAX,
        f64::INFINITY,
        f64::NAN,
        -1e22,
    ];
    let small = [0.5, limit - 1e-6, -3.0, 1e6, 0.0, -0.0, 1e-30, 2.0];
    let mut mixed: Vec<f64> = small
        .iter()
        .zip(&large)
        .flat_map(|(a, b)| [*a, *b])
        .collect();
    mixed.extend([1.0, 2.0, 3.0]);
    let compile = |c: &Config| -> Result<Application> {
        Compiler::with_config(c.clone()).compile_params(&[], &outs, &[x.clone()])
    };
    for (name, variant) in VARIANTS {
        let mut c = config("native");
        variant(&mut c);
        c.set_inline_math_all(true);
        for xs in [&large[..], &small[..], &mixed[..]] {
            let app = compile(&c)?.seal()?;
            let mut one = vec![0.0; 3 * xs.len()];
            for (x, y) in xs.iter().zip(one.chunks_mut(3)) {
                app.evaluate(&[*x], y);
                if x.is_nan() || x.abs() >= limit {
                    let want = [x.sin(), x.cos()];
                    assert_bits(&y[..2], &want, &format!("{name}: sin, cos({x:e})"));
                }
            }
            let mut app = compile(&c)?;
            app.prepare_simd();
            let mut all = vec![0.0; 3 * xs.len()];
            app.seal()?.evaluate_matrix(xs, &mut all, xs.len());
            if c.simd_branch() {
                // the inlined functions' values or the C functions' (MinGW's are inaccurate here)
                for (i, a) in all.iter().enumerate() {
                    let x = xs[i / 3];
                    let library = [x.sin(), x.cos(), x.sin() * x][i % 3];
                    let same = |b: f64| a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan());
                    assert!(same(one[i]) || same(library), "{x:e}: {a:e} {:e}", one[i]);
                }
            } else {
                assert_bits(&all, &one, name);
            }
        }
    }
    Ok(())
}

/// What is saved is the MIR with the calls of the C functions, whatever the options
#[test]
fn saved_as_without() -> Result<()> {
    for (name, variant) in VARIANTS {
        let mir = |math: fn(&mut Config)| -> Result<serde_json::Value> {
            let mut c = config("native");
            variant(&mut c);
            math(&mut c);
            let mut v: serde_json::Value = serde_json::from_str(&compile(&c)?.to_json()?)?;
            Ok(serde_json::json!([
                v["mir"].take(),
                v["program"]["builder"].take()
            ]))
        };
        let text = mir(|_| {})?;
        if name.starts_with("compress") {
            // (compress mode's funclets are not in the same order in every run)
            for math in [Config::set_inline_math, Config::set_inline_math_all] {
                let mut c = config("native");
                variant(&mut c);
                math(&mut c, true);
                let text = compile(&c)?.to_json()?;
                assert!(
                    !text.contains("@libm_") && !text.contains("Pow2i"),
                    "{name}"
                );
            }
            continue;
        }
        assert_eq!(text, mir(|c| c.set_inline_math(true))?, "{name}");
        assert_eq!(text, mir(|c| c.set_inline_math_all(true))?, "{name}");
    }
    Ok(())
}

/// The labels of the funclets are reserved: a file cannot define them
#[test]
fn reserved_labels() -> Result<()> {
    let c = config("native");
    let mut v: serde_json::Value = serde_json::from_str(&compile(&c)?.to_json()?)?;
    let label = serde_json::json!({"Label": {"label": "@libm_sin"}});
    v["mir"]["code"].as_array_mut().unwrap().insert(0, label);
    let error = Application::from_json(&v.to_string(), &c).err().unwrap();
    assert!(format!("{error:#}").contains("reserved"), "{error:#}");
    Ok(())
}

/// A function of the user's shadows the library's
#[test]
fn user_functions() -> Result<()> {
    extern "C" fn mine(x: f64) -> f64 {
        x + 100.0
    }
    let mut df = Defuns::new();
    df.add_unary("sin", mine);
    let mut c = config("native");
    c.set_defuns(df);
    c.set_inline_math_all(true);
    let x = var("x");
    let compile = || {
        Compiler::with_config(c.clone()).compile_params(&[], &[&x.sin() + &x.exp()], &[x.clone()])
    };
    let xs: Vec<f64> = (0..19).map(|k| k as f64 * 0.125).collect();
    let mut app = compile()?;
    app.prepare_simd();
    let mut outs = vec![0.0; xs.len()];
    app.seal()?.evaluate_matrix(&xs, &mut outs, xs.len());
    for (x, y) in xs.iter().zip(&outs) {
        assert!((y - (x + 100.0 + x.exp())).abs() < 1e-12, "{x}: {y}");
    }
    Ok(())
}

/// No effect where the functions cannot be inlined: code without fused multiply-adds, programs that
/// call none
#[test]
fn no_effect() -> Result<()> {
    let has = |app: &Application| {
        app.mirs.iter().any(|(k, _)| {
            matches!(
                k,
                MirKind::MathSimd | MirKind::MathShared | MirKind::MathWide
            )
        })
    };
    let mut c = config("native");
    c.set_inline_math_all(true);
    assert_eq!(has(&compile(&c)?), inlines());
    c.set_complex(true); // (`erf` has no complex function)
    assert_eq!(has(&compile_complex(&c)?), inlines());
    #[cfg(target_arch = "x86_64")]
    {
        let mut c = config("amd-sse");
        c.set_inline_math_all(true);
        assert!(!c.inline_math() && !has(&compile(&c)?));
    }
    let mut c = config("native");
    c.set_inline_math_all(true);
    let x = var("x");
    let app = Compiler::with_config(c).compile_params(&[], &[&x * &x], &[x.clone()])?;
    assert!(!has(&app));
    Ok(())
}

/// The options in `ty` strings, `symjit.toml` and saved files
#[test]
fn options() -> Result<()> {
    let c = base_config();
    assert!(!c.inline_math() && !c.inline_math_all());
    let c = Config::from_name("arm;inline_math=true", 0)?;
    assert!(c.inline_math() && !c.inline_math_all());
    let c = Config::from_name("arm;inline_math_all=true", 0)?;
    assert!(c.inline_math() && c.inline_math_all());
    assert_eq!(c.opt_ext, 0x20);
    let path = std::env::temp_dir().join(format!("symjit_inline_{}.toml", std::process::id()));
    let path = path.to_str().unwrap();
    c.to_toml(path);
    let back = Config::from_toml(path, 0)?;
    std::fs::remove_file(path)?;
    assert_eq!(back.opt_ext, 0x20);
    Ok(())
}

/// Every architecture's kernels compile and pass the register verifier, and their code decodes
#[cfg(feature = "disasm")]
#[test]
fn verified_for_every_architecture() -> Result<()> {
    use symjit::DisassemblerOptions;
    for ty in ["amd-avx;avx512=true", "arm", "riscv"] {
        for (name, variant) in VARIANTS {
            for math in [Config::set_inline_math, Config::set_inline_math_all] {
                let mut c = config(ty);
                variant(&mut c);
                math(&mut c, true);
                let mut app = compile(&c).map_err(|e| e.context(format!("{ty} {name}")))?;
                if ty == "riscv" {
                    continue;
                }
                let listing = app.disassemble("simd", &DisassemblerOptions::new())?;
                assert!(listing.contains("libm_exp"), "{ty} {name}\n{listing}");
                assert!(!listing.contains(".byte"), "{ty} {name}");
            }
        }
    }
    Ok(())
}

/// The f32 kernels: none of a kernel with the functions inlined (their exponent operations have no f32
/// form), and the scalar one is as without the option if only the SIMD kernel has them
#[test]
fn f32_kernels() -> Result<()> {
    if !inlines() {
        return Ok(());
    }
    use symjit::F32Kernel;
    let ok = |c: &Config, kernel| -> Result<bool> { Ok(compile(c)?.downgrade_f32(kernel).is_ok()) };
    let mut c = config("native");
    let plain = ok(&c, F32Kernel::Scalar)?;
    c.set_inline_math(true);
    assert_eq!(ok(&c, F32Kernel::Scalar)?, plain);
    assert!(!ok(&c, F32Kernel::Simd)?);
    c.set_inline_math_all(true);
    assert!(!ok(&c, F32Kernel::Scalar)?);
    Ok(())
}

const COMPLEX_NAMES: [&str; 17] = [
    "exp", "sin", "cos", "sinh", "cosh", "tanh", "coth", "sech", "csch", "ln", "log10", "tan",
    "cot", "sec", "csc", "arctan", "arctanh",
];

/// Of two complex arguments: every function, nested calls, values that live across many calls, repeated
/// shapes
fn complex_model() -> (Vec<Expr>, Vec<Expr>) {
    let (x, y) = (var("x"), var("y"));
    let mut outs: Vec<Expr> = COMPLEX_NAMES.iter().map(|n| call(n, &x)).collect();
    let xy = &(&x * &y) + &Expr::from(0.25);
    let mut sum = xy.clone();
    for (i, n) in COMPLEX_NAMES.iter().enumerate() {
        let arg = &(&y * &Expr::from(0.5 + 0.1 * i as f64)) + &x;
        sum = &(&sum + &(&call(n, &arg) * &xy)) - &x;
    }
    outs.push(sum);
    outs.push((&x.sin().exp() + &y.cos()).sin());
    let shape = |a: f64| &(&(&x * &Expr::from(a)).sin() * &y.exp()) + &(&y - &Expr::from(a)).cos();
    outs.push(&(&shape(0.5) + &shape(1.5)) * &(&shape(1.25) - &shape(0.75)));
    (vec![x, y], outs)
}

fn compile_complex(c: &Config) -> Result<Application> {
    let (vars, outs) = complex_model();
    Compiler::with_config(c.clone()).compile_params(&[], &outs, &vars)
}

fn complex_config(ty: &str) -> Config {
    let mut c = config(ty);
    c.set_complex(true);
    c.set_fastmath(false);
    c
}

/// `n` rows of two complex numbers
fn complex_rows(n: usize) -> Vec<f64> {
    (0..4 * n)
        .map(|i| 0.1 + 1.7 * (i as f64 * 0.7391).sin())
        .collect()
}

fn complex_matrix(mut app: Application, args: &[f64]) -> Result<Vec<f64>> {
    let n = args.len() / 4;
    let mut outs = vec![0.0; n * 2 * complex_model().1.len()];
    app.prepare_simd();
    assert_eq!(app.compiled_simd.is_some(), app.config.use_simd());
    app.seal()?.evaluate_matrix(args, &mut outs, n);
    Ok(outs)
}

fn assert_close(got: &[f64], want: &[f64], tag: &str) {
    assert_eq!(got.len(), want.len());
    for (i, (g, w)) in got.chunks(2).zip(want.chunks(2)).enumerate() {
        let (d, size) = ((g[0] - w[0]).hypot(g[1] - w[1]), w[0].hypot(w[1]));
        assert!(
            d <= 1e-11 * size.max(1.0),
            "{tag}, value {i}: {g:?}, not {w:?}"
        );
    }
}

/// The SIMD kernels of a complex program, whose real MIR (`complexify`) has the complex functions
#[test]
fn complex_programs() -> Result<()> {
    if !inlines() || !complex_config("native").use_simd() || cfg!(target_arch = "riscv64") {
        return Ok(());
    }
    let args = complex_rows(195); // 8 k + 3 rows
    let more: [Variant; 3] = [
        ("stable_math", |c| c.set_stable_math(true)),
        ("fast_complex", |c| c.set_fast_complex(true)),
        ("fast_complex opt3 simd512", |c| {
            c.set_fast_complex(true);
            c.set_opt_level(3);
            c.enable_simd512(true)
        }),
    ];
    for (name, variant) in VARIANTS.into_iter().chain(more) {
        let mut c = complex_config("native");
        variant(&mut c);
        let plain = complex_matrix(compile_complex(&c)?, &args)?;
        c.set_inline_math(true);
        let app = compile_complex(&c)?;
        assert!(app.mirs.contains(MirKind::MathSimd));
        let got = complex_matrix(app, &args)?;
        assert_close(&got, &plain, name);
        // the last row is always the scalar kernel's (the C functions)
        let last = plain.len() - plain.len() / 195;
        assert_ne!(got[..last], plain[..last], "{name}");
        assert_bits(&got[last..], &plain[last..], name);
        // saved as without the option (but the option itself), and loaded
        let mut bytes = Vec::new();
        compile_complex(&c)?.save(&mut bytes)?;
        let loaded = Application::load(&mut &bytes[..], &c)?;
        assert!(loaded.mirs.contains(MirKind::MathSimd));
        assert_bits(
            &complex_matrix(loaded, &args)?,
            &got,
            &format!("{name} loaded"),
        );
    }
    Ok(())
}

/// `inline_math_all` in complex programs: the functions have the same bits in the scalar and SIMD kernels
/// and the interpreter, also for blocks of rows with real and complex arguments, and arguments that go to
/// the C functions. The products around them do not: the interpreter does not fuse them, and the NEON
/// kernel fuses the other half; on x86-64 whole programs agree between the kernels.
#[test]
fn complex_functions_have_the_same_bits() -> Result<()> {
    if !inlines() {
        return Ok(());
    }
    let width = 2 * complex_model().1.len();
    let mut args = complex_rows(195);
    for row in 64..128 {
        if row >= 96 || row % 3 > 0 {
            (args[4 * row + 1], args[4 * row + 3]) = (0.0, -0.0);
        }
    }
    (args[4 * 130], args[4 * 140 + 1], args[4 * 150]) = (800.0, 1e10, f64::NAN);
    let rows = |mut app: Application, simd: bool| -> Result<Vec<f64>> {
        let mut outs = vec![0.0; 195 * width];
        if app.config.is_bytecode() {
            app.evaluate_matrix(&args, &mut outs, 195);
        } else if simd {
            app.prepare_simd();
            let has = app.config.use_simd() && !cfg!(target_arch = "riscv64");
            assert_eq!(app.compiled_simd.is_some(), has);
            app.seal()?.evaluate_matrix(&args, &mut outs, 195);
        } else {
            let app = app.seal()?;
            for (x, y) in args.chunks(4).zip(outs.chunks_mut(width)) {
                app.evaluate(x, y);
            }
        }
        Ok(outs)
    };
    let functions = |outs: &[f64]| -> Vec<f64> {
        let first = |row: &[f64]| row[..2 * COMPLEX_NAMES.len()].to_vec();
        outs.chunks(width).flat_map(first).collect()
    };
    let mut c = complex_config("bytecode");
    c.set_inline_math_all(true);
    let want = functions(&rows(compile_complex(&c)?, false)?);
    for (name, variant) in VARIANTS {
        for fast_complex in [false, true] {
            let mut c = complex_config("native");
            variant(&mut c);
            c.set_fast_complex(fast_complex);
            let library = rows(compile_complex(&c)?, false)?;
            c.set_inline_math_all(true);
            let tag = format!("{name} fast_complex={fast_complex}");
            let app = compile_complex(&c)?;
            assert!(app.mirs.contains(MirKind::MathShared) && app.compiled.is_some());
            let got = rows(app, false)?;
            assert_bits(&functions(&got), &want, &format!("{tag} single"));
            assert_ne!(got[..width], library[..width], "{tag}");
            assert_close(&got[..64 * width], &library[..64 * width], &tag);
            if name != "simd_branch" {
                // (which computes a mixed block with one function for all lanes)
                let all = rows(compile_complex(&c)?, true)?;
                assert_bits(&functions(&all), &want, &format!("{tag} matrix"));
                assert_close(&all[..64 * width], &got[..64 * width], &tag);
                if !c.is_arm64() {
                    assert_bits(&all, &got, &format!("{tag} matrix, all"));
                }
            }
            let mut bytes = Vec::new();
            compile_complex(&c)?.save(&mut bytes)?;
            let loaded = Application::load(&mut &bytes[..], &c)?;
            assert_eq!(loaded.config.fast_complex(), c.fast_complex()); // (RISC-V has none)
            assert_bits(&rows(loaded, false)?, &got, &format!("{tag} loaded"));
        }
    }
    Ok(())
}

/// Arguments with a part at or above its limit, infinities and NaN: the values of the C functions, also
/// for the rows that share a block with them
#[test]
fn complex_arguments_out_of_range() -> Result<()> {
    if !inlines() || !complex_config("native").use_simd() || cfg!(target_arch = "riscv64") {
        return Ok(());
    }
    let special = [
        1e308,
        709.0,
        -709.0,
        710.5,
        800.0,
        -1e4,
        1073741824.0,
        -1e12,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
    ];
    let mut z: Vec<f64> = Vec::new();
    for (i, s) in special.iter().enumerate() {
        for other in [0.0, 0.7, -3.0, *s] {
            for (re, im) in [(*s, other), (other, *s)] {
                z.extend([re, im]);
                // other lanes of the block within the limits, or not
                for k in 0..(i % 4) {
                    z.extend([0.3 * k as f64, 1.0 - k as f64]);
                }
            }
        }
    }
    let n = z.len() / 2;
    let x = var("x");
    let outs: Vec<Expr> = COMPLEX_NAMES.iter().map(|n| call(n, &x)).collect();
    for simd512 in [false, true] {
        for branch in [false, true] {
            let mut c = complex_config("native");
            c.enable_simd512(simd512);
            c.set_simd_branch(branch);
            let run = |c: &Config| -> Result<Vec<f64>> {
                let mut app =
                    Compiler::with_config(c.clone()).compile_params(&[], &outs, &[x.clone()])?;
                app.prepare_simd();
                assert!(app.compiled_simd.is_some());
                let mut ys = vec![0.0; 2 * n * outs.len()];
                app.seal()?.evaluate_matrix(&z, &mut ys, n);
                Ok(ys)
            };
            let want = run(&c)?;
            c.set_inline_math(true);
            let got = run(&c)?;
            for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                let (row, f) = (i / 2 / outs.len(), COMPLEX_NAMES[i / 2 % outs.len()]);
                let arg = &z[2 * row..2 * row + 2];
                // (the C functions subtract two logarithms)
                let lost = if f.starts_with("arc") { 4e-15 } else { 0.0 };
                let same = g.to_bits() == w.to_bits() || (g.is_nan() && w.is_nan());
                assert!(
                    same || (g - w).abs() <= 2e-14 * w.abs() + lost,
                    "{f}({arg:?}), part {}: {g:e}, not {w:e}",
                    i % 2
                );
            }
        }
    }
    Ok(())
}

/// The functions of a dot product of real vectors in a complex program, `x`, `y`, `z` and `w` being
/// parameters that nobody says are real
fn dot_products() -> (Vec<Expr>, Vec<Expr>) {
    let v: Vec<Expr> = ["x", "y", "z", "w"].iter().map(|n| var(n)).collect();
    let dot = &(&v[0] * &v[1]) + &(&v[2] * &v[3]);
    let outs = COMPLEX_NAMES.iter().map(|n| call(n, &dot)).collect();
    (v, outs)
}

/// Real arguments (an imaginary part of 0 or -0 in every lane) take the functions of real arguments: the
/// bits of a real program's, with a zero (or, for a negative logarithm, +-pi) as the imaginary part;
/// a block of rows with one complex argument takes the complex functions, not the scalar kernel
#[test]
fn real_arguments_of_complex_programs() -> Result<()> {
    if !inlines() || !complex_config("native").use_simd() || cfg!(target_arch = "riscv64") {
        return Ok(());
    }
    let (vars, outs) = dot_products();
    let (n, m) = (64, outs.len()); // whole blocks
    let xs: Vec<f64> = (0..4 * n)
        .map(|i| 1.9 * (i as f64 * 0.7391).sin())
        .collect();
    for (name, variant) in VARIANTS {
        let run = |c: &Config, xs: &[f64], width: usize| -> Result<Vec<f64>> {
            let mut app = Compiler::with_config(c.clone()).compile_params(&[], &outs, &vars)?;
            app.prepare_simd();
            assert!(app.compiled_simd.is_some());
            let mut ys = vec![0.0; n * m * width];
            app.seal()?.evaluate_matrix(xs, &mut ys, n);
            Ok(ys)
        };
        let mut c = config("native");
        c.set_fastmath(false);
        variant(&mut c);
        c.set_inline_math(true);
        let real = run(&c, &xs, 1)?;
        c.set_complex(true);
        let mut z: Vec<f64> = xs.iter().flat_map(|x| [*x, 0.0]).collect();
        let got = run(&c, &z, 2)?;
        c.set_inline_math(false);
        let library = run(&c, &z, 2)?;
        for (i, r) in real.iter().enumerate() {
            let (f, g, l) = (
                COMPLEX_NAMES[i % m],
                &got[2 * i..][..2],
                &library[2 * i..][..2],
            );
            if matches!(f, "ln" | "log10" | "arctanh") && r.is_nan() {
                assert!(
                    g[1].abs() > 1.0 && (g[1] - l[1]).abs() < 1e-15,
                    "{name} {f}: {g:?}"
                );
            } else {
                assert_eq!(g[0].to_bits(), r.to_bits(), "{name} {f}, value {i}");
                assert_eq!(g[1], 0.0, "{name} {f}");
                assert_eq!(
                    g[1].is_sign_negative(),
                    l[1].is_sign_negative(),
                    "{name} {f}"
                );
            }
            assert!(
                (g[0] - l[0]).abs() <= 1e-13 * l[0].abs(),
                "{name} {f}: {g:?} {l:?}"
            );
        }
        // every eighth row complex: none of the blocks real, and none left to the scalar kernel
        for row in (0..n).step_by(2) {
            z[8 * row + 1] = 0.3;
        }
        let library = run(&c, &z, 2)?;
        c.set_inline_math(true);
        let got = run(&c, &z, 2)?;
        assert_close(&got, &library, &format!("{name} mixed"));
        let differ = (0..n).filter(|r| got[2 * m * r..][..2 * m] != library[2 * m * r..][..2 * m]);
        assert!(differ.count() > n / 2, "{name}: the scalar kernel's rows");
    }
    Ok(())
}

/// The names of Symbolica's functions in its Python interface have a namespace; one of another namespace is
/// not a built-in function
#[test]
fn symbolica_names() -> Result<()> {
    let model = |f: &str| {
        format!(
            "([('mul', ('temp', 0), [('param', 0), ('param', 1)], 0), \
             ('fun', ('out', 0), {f}, [], [('temp', 0)], False)], 1, [])"
        )
    };
    for complex in [false, true] {
        let mut c = config("native");
        c.set_complex(complex);
        for name in [
            "exp",
            "symbolica::exp",
            "symbolica::csch",
            "symbolica::tan",
            "symbolica::atan",
            "symbolica::atanh",
        ] {
            let app = Compiler::with_config(c.clone())
                .translate(model(name), 2)?
                .seal()?;
            let x = 0.75 * 0.5f64;
            let want = match name {
                "symbolica::csch" => 1.0 / x.sinh(),
                "symbolica::tan" => x.tan(),
                "symbolica::atan" => x.atan(),
                "symbolica::atanh" => x.atanh(),
                _ => x.exp(),
            };
            let mut y = [0.0; 2];
            if complex {
                app.evaluate(&[0.75, 0.0, 0.5, 0.0], &mut y);
            } else {
                app.evaluate(&[0.75, 0.5], &mut y[..1]);
            }
            assert!((y[0] - want).abs() < 1e-14 && y[1] == 0.0, "{name}: {y:?}");
        }
        let other = Compiler::with_config(c.clone()).translate(model("python::csch"), 2);
        assert!(other.is_err());
    }
    Ok(())
}

/// Complex kernels compile and pass the register verifier
#[cfg(feature = "disasm")]
#[test]
fn complex_verified_for_every_architecture() -> Result<()> {
    use symjit::DisassemblerOptions;
    for ty in ["amd-avx;avx512=true", "arm", "riscv"] {
        for (name, variant) in VARIANTS {
            let mut c = complex_config(ty);
            variant(&mut c);
            c.set_inline_math_all(true);
            c.set_fast_complex(true);
            let mut app = compile_complex(&c).map_err(|e| e.context(format!("{ty} {name}")))?;
            let listing = app.disassemble("scalar", &DisassemblerOptions::new())?;
            assert!(listing.contains("libm_cplx_csch_re"), "{ty} {name} scalar");
            if ty == "riscv" {
                continue;
            }
            c.set_inline_math_all(false);
            c.set_inline_math(true);
            let mut app = compile_complex(&c).map_err(|e| e.context(format!("{ty} {name}")))?;
            let listing = app.disassemble("simd", &DisassemblerOptions::new())?;
            for f in [
                "libm_cplx_exp",
                "libm_cplx_exp_re",
                "libm_cplx_ln",
                "libm_cplx_csch_re",
                "libm_cplx_tan",
                "libm_cplx_arctanh_re",
            ] {
                assert!(listing.contains(f), "{ty} {name}: {f}\n{listing}");
            }
            assert!(!listing.contains(".byte"), "{ty} {name}");
        }
    }
    Ok(())
}
