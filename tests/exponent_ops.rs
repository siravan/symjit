//! The exponent-field operations (`UniOp::Pow2i`, `GetExp`, `GetMant`), bit for bit on every
//! kernel. No front end emits them (they are internal, for the inlined math functions), so the
//! tests reach them through MIR JSON: a compiled model's `floor` instructions are replaced by
//! the operation and the application is loaded back (`Application::from_json`), as pacrunner's
//! fragments are. Every kernel (scalar, SIMD with a tail, fast, the AVX-512 and wide kernels at
//! opt_level 3, complex and fast-complex) and the bytecode interpreter give the reference's bits
//! (below, written independently of `utils::pow2i`, `getexp`, `getmant`).
mod common;
use common::base_config;

use anyhow::Result;
use num_complex::Complex;
use serde_json::Value;
use symjit::{var, Application, Compiler, Config, F32Kernel, Storage};

/// 2^round(x) for an integer x in [-1022, 1023]; in general the low 12 bits of x + 1023
/// (rounded, ties to even) become the sign and exponent field (`utils::pow2i`)
fn pow2i(x: f64) -> f64 {
    f64::from_bits((x + f64::from_bits(0x4338_0000_0000_03ff)).to_bits() << 52)
}

/// the exponent field minus 1023 (`utils::getexp`)
fn getexp(x: f64) -> f64 {
    (((x.to_bits() >> 52) & 0x7ff) as i64 - 1023) as f64
}

/// the sign and the mantissa of x with the exponent of 1.0 (`utils::getmant`)
fn getmant(x: f64) -> f64 {
    f64::from_bits(x.to_bits() & !0x7ff0_0000_0000_0000 | 0x3ff0_0000_0000_0000)
}

const OPS: [(&str, fn(f64) -> f64); 3] =
    [("Pow2i", pow2i), ("GetExp", getexp), ("GetMant", getmant)];

fn inputs() -> Vec<f64> {
    let mut xs = vec![
        0.0,
        -0.0,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
        -f64::NAN,
        5e-324,
        -2.2e-308,
        f64::MIN_POSITIVE,
        f64::MAX,
        -f64::MAX,
        1e300,
        -1e300,
        0.5,
        1.5,
        2.5,
        -0.5,
        -1.5,
        3.0e15,
        -3.0e15,
        1.25e-310,
    ];
    xs.extend((-1100..=1100).map(|k| k as f64));
    xs.extend((0..400).map(|i| (i as f64 * 0.731).sin() * 10f64.powi(i % 600 - 300)));
    xs
}

/// `app`'s JSON with every `floor` of its MIR replaced by `op` (`count` of them), and the
/// configuration type set to `ty` (`None`: as it is)
fn replaced(app: &Application, op: &str, count: usize, ty: Option<&str>) -> Result<String> {
    let mut v: Value = serde_json::from_str(&app.to_json()?)?;
    let mut n = 0;
    for q in v["mir"]["code"].as_array_mut().unwrap() {
        if q["Uni"]["op"] == "Floor" {
            q["Uni"]["op"] = Value::from(op);
            n += 1;
        }
    }
    assert_eq!(n, count, "the model's floor instructions");
    if let Some(ty) = ty {
        v["program"]["config"]["ty"] = Value::from(ty);
    }
    Ok(v.to_string())
}

fn bits(x: f64) -> u64 {
    x.to_bits()
}

type Variant = (&'static str, fn(&mut Config));

fn variants() -> Vec<Variant> {
    vec![
        ("opt0", |c| c.set_opt_level(0)),
        ("opt1", |c| c.set_opt_level(1)),
        ("opt2", |c| c.set_opt_level(2)),
        ("opt3", |c| c.set_opt_level(3)),
        ("no-fastmath", |c| c.set_fastmath(false)),
        ("no-simd", |c| c.set_simd(false)),
        ("simd512", |c| c.enable_simd512(true)),
        ("simd512-opt3", |c| {
            c.enable_simd512(true);
            c.set_opt_level(3)
        }),
        ("simd512-opt3-no-fastmath", |c| {
            c.enable_simd512(true);
            c.set_opt_level(3);
            c.set_fastmath(false)
        }),
    ]
}

/// a * b + c rounded once, as the kernels' `vfmadd` gives it: the CPU's FMA where there is one
/// (`mul_add` calls the C library's `fma`, which MinGW's computes in software, off by an ulp for
/// some inputs: tests under Wine failed)
fn fma(a: f64, b: f64, c: f64) -> f64 {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("fma") {
        #[target_feature(enable = "fma")]
        fn hardware(a: f64, b: f64, c: f64) -> f64 {
            use std::arch::x86_64::*;
            _mm_cvtsd_f64(_mm_fmadd_sd(_mm_set_sd(a), _mm_set_sd(b), _mm_set_sd(c)))
        }
        return unsafe { hardware(a, b, c) };
    }
    a.mul_add(b, c)
}

fn config(complex: bool, variant: fn(&mut Config)) -> Config {
    let mut c = base_config(); // `symbolica`: x is a parameter
    c.set_opt_level(2);
    c.set_simd(true);
    c.set_fastmath(true);
    c.set_complex(complex);
    variant(&mut c);
    c
}

/// The application of `text`, with its SIMD kernel (`seal` does not prepare it: without it
/// `evaluate_matrix` runs the scalar kernel), which every target but RISC-V has
fn loaded(text: &str, c: &Config, tag: &str) -> Result<symjit::Applet> {
    let mut app = Application::from_json(text, c)?;
    app.prepare_simd();
    if c.use_simd() && !cfg!(target_arch = "riscv64") {
        assert!(app.compiled_simd.is_some(), "{tag}: no SIMD kernel");
    }
    app.seal()
}

/// op(x) and op(x * x) + x * x (an operand in a register, and `dst` = `s1` in the MIR)
fn real_model(config: Config) -> Result<Application> {
    let x = var("x");
    let xx = &x * &x;
    let outs = [x.floor(), &xx.floor() + &xx];
    Compiler::with_config(config).compile_params(&[], &outs, &[x])
}

#[test]
fn reference_functions() {
    for k in -1022..=1023 {
        assert_eq!(pow2i(k as f64), 2f64.powi(k), "pow2i({k})");
    }
    assert_eq!(pow2i(-1023.0).to_bits(), 0);
    assert_eq!(pow2i(1024.0), f64::INFINITY);
    assert_eq!(pow2i(2.5), 8.0); // ties to even
    assert_eq!(pow2i(1.5), 2.0);
    assert_eq!(pow2i(f64::NAN).to_bits(), 0);
    for x in inputs() {
        if x.is_normal() {
            let (e, m) = (getexp(x), getmant(x));
            assert!((1.0..2.0).contains(&m.abs()), "getmant({x:e})");
            assert_eq!(m * pow2i(e), x, "getmant({x:e}) * 2^getexp");
        }
    }
    assert_eq!(getexp(0.0), -1023.0);
    assert_eq!(getexp(-f64::NAN), 1024.0);
    assert_eq!(getmant(-0.0), -1.0);
    assert_eq!(getmant(f64::INFINITY), 1.0);
}

/// The scalar and SIMD kernels (with a tail) of every variant and the bytecode interpreter give
/// the reference's bits.
#[test]
fn real_kernels() -> Result<()> {
    let xs = inputs();
    for (op, f) in OPS {
        for (name, variant) in variants() {
            let c = config(false, variant);
            let model = real_model(c.clone())?;
            let tag = format!("{op} {name}");
            // (a bytecode application is not sealed: its own `evaluate_matrix` interprets)
            let interp = Application::from_json(&replaced(&model, op, 2, Some("bytecode"))?, &c)?;
            let app = loaded(&replaced(&model, op, 2, None)?, &c, &tag)?;

            // op(x) is the reference's; op(x * x) + x * x is rounded once or twice (with
            // `fastmath`, a fused multiply-add, which the interpreter rounds twice)
            let check = |what: &str, i: usize, got: [f64; 2]| {
                let x = xs[i];
                let xx = x * x;
                let plain = f(xx) + xx;
                let fused = fma(x, x, f(xx));
                assert_eq!(bits(got[0]), bits(f(x)), "{tag} {what} x = {x:e}");
                assert!(
                    bits(got[1]) == bits(plain) || (c.fastmath() && bits(got[1]) == bits(fused)),
                    "{tag} {what} x = {x:e}: {:e}",
                    got[1]
                );
            };

            let mut outs = vec![0.0; 2 * xs.len()];
            interp.evaluate_matrix(&xs, &mut outs, xs.len());
            for i in 0..xs.len() {
                check("bytecode", i, [outs[2 * i], outs[2 * i + 1]]);
            }
            // one point at a time (the scalar kernel)
            for (i, x) in xs.iter().enumerate() {
                let mut outs = [0.0; 2];
                app.evaluate(&[*x], &mut outs);
                check("scalar", i, outs);
            }
            // as a matrix (the SIMD kernel and the scalar one for the tail)
            let mut outs = vec![0.0; 2 * xs.len()];
            app.evaluate_matrix(&xs, &mut outs, xs.len());
            for i in 0..xs.len() {
                check("matrix", i, [outs[2 * i], outs[2 * i + 1]]);
            }
        }
    }
    Ok(())
}

/// The fast kernel (arguments in registers) of a model of one state and one output.
#[test]
#[cfg_attr(
    target_arch = "riscv64",
    ignore = "the RISC-V fast kernel is not tested here (see machine_labels)"
)]
fn fast_kernel() -> Result<()> {
    let xs = inputs();
    for (op, f) in OPS {
        for opt in [0, 2, 3] {
            let mut c = base_config();
            c.set_symbolica(false);
            c.set_opt_level(opt);
            let x = var("x");
            let model = Compiler::with_config(c.clone()).compile(&[x.clone()], &[x.floor()])?;
            let mut app = Application::from_json(&replaced(&model, op, 1, None)?, &c)?;
            let fast = app.get_fast().expect("a fast kernel") as usize;
            let fast: extern "C" fn(f64) -> f64 = unsafe { std::mem::transmute(fast) };
            for x in xs.iter() {
                assert_eq!(bits(fast(*x)), bits(f(*x)), "{op} opt{opt} fast x = {x:e}");
            }
        }
    }
    Ok(())
}

/// Complex kernels (complexified and fast complex) apply the operation to the real part and
/// return a real.
#[test]
fn complex_kernels() -> Result<()> {
    let xs: Vec<Complex<f64>> = inputs()
        .iter()
        .enumerate()
        .map(|(i, &x)| Complex::new(x, (i as f64 - 1000.0) * 0.375))
        .collect();
    for (op, f) in OPS {
        for fast_complex in [true, false] {
            for (name, variant) in variants() {
                let mut c = config(true, variant);
                c.set_fast_complex(fast_complex);
                let x = var("x");
                let model = Compiler::with_config(c.clone()).compile_params(
                    &[],
                    &[x.floor()],
                    std::slice::from_ref(&x),
                )?;
                let tag = format!("{op} {name} fast_complex={fast_complex}");
                let text = replaced(&model, op, 1, None)?;
                let app = loaded(&text, &c, &tag)?;
                let interp =
                    Application::from_json(&replaced(&model, op, 1, Some("bytecode"))?, &c)?;
                let mut outs = vec![Complex::new(0.0, 0.0); xs.len()];
                app.evaluate_matrix(&xs, &mut outs, xs.len());
                let mut want = vec![Complex::new(0.0, 0.0); xs.len()];
                interp.evaluate_matrix(&xs, &mut want, xs.len());
                for ((z, got), w) in xs.iter().zip(&outs).zip(&want) {
                    let r = f(z.re);
                    assert!(
                        bits(w.re) == bits(r) && w.im == 0.0,
                        "{tag} bytecode z = {z}: {w}"
                    );
                    assert!(
                        bits(got.re) == bits(r) && got.im == 0.0,
                        "{tag} z = {z}: {got} != {r}"
                    );
                }
                for (z, w) in xs.iter().zip(&want).step_by(97) {
                    let mut out = [Complex::new(0.0, 0.0)];
                    app.evaluate(&[*z], &mut out);
                    assert_eq!(
                        (bits(out[0].re), bits(out[0].im)),
                        (bits(w.re), bits(w.im)),
                        "{tag} scalar z = {z}"
                    );
                }
            }
        }
    }
    Ok(())
}

/// A saved application with the operations loads with them (`.sjb`, the binary MIR), and the
/// f32 kernels refuse them (no f32 rule yet).
#[test]
fn saved_and_f32() -> Result<()> {
    let xs = inputs();
    for (op, f) in OPS {
        let c = config(false, |_| {});
        let model = real_model(c.clone())?;
        let mut app = Application::from_json(&replaced(&model, op, 2, None)?, &c)?;
        let mut sjb = Vec::new();
        app.save(&mut sjb)?;
        let loaded = Application::load(&mut &sjb[..], &c)?.seal()?;
        let mut outs = vec![0.0; 2 * xs.len()];
        loaded.evaluate_matrix(&xs, &mut outs, xs.len());
        for (i, x) in xs.iter().enumerate() {
            assert_eq!(bits(outs[2 * i]), bits(f(*x)), "{op} sjb x = {x:e}");
        }
        for kernel in [F32Kernel::Scalar, F32Kernel::Simd] {
            assert!(
                app.downgrade_f32(kernel).is_err(),
                "{op}: an f32 {kernel:?} kernel"
            );
        }
    }
    Ok(())
}

/// The disassembler decodes every kernel with the operations, on every architecture (the code
/// for another architecture than the host's is compiled, not run): no `.byte` in the listings.
#[cfg(feature = "disasm")]
#[test]
fn disassembled() -> Result<()> {
    use symjit::disasm::DisassemblerOptions;
    for (ty, simd512) in [
        ("amd", false),
        ("amd", true),
        ("arm", false),
        ("riscv", false),
    ] {
        // RISC-V has no SIMD kernel, nor x86 code compiled on a host without AVX (every
        // non-x86 host: the SSE fallback)
        let x86_simd = Config::from_name("amd", base_config().opt)?.has_avx();
        let kinds: &[&str] = if ty == "riscv" || (ty == "amd" && !x86_simd) {
            &["scalar", "fast"]
        } else {
            &["scalar", "simd", "fast"]
        };
        for (op, _) in OPS {
            for opt in [0, 2, 3] {
                let mut c = Config::from_name(ty, base_config().opt)?;
                c.set_symbolica(false);
                c.set_simd(true);
                c.enable_simd512(simd512);
                c.set_opt_level(opt);
                let x = var("x");
                let xx = &x * &x;
                // one output (a fast kernel), `dst` = `s1` and not
                let f = &x.floor() + &xx.floor();
                let model = Compiler::with_config(c.clone()).compile(&[x.clone()], &[f])?;
                let mut app = Application::from_json(&replaced(&model, op, 2, None)?, &c)?;
                for kind in kinds {
                    let tag = format!("{ty} simd512={simd512} {op} opt{opt} {kind}");
                    let listing = app.disassemble(kind, &DisassemblerOptions::new())?;
                    assert!(!listing.contains(".byte"), "{tag}:\n{listing}");
                    let name = match op {
                        "Pow2i" => ["sll", "shl", "slli"],
                        "GetExp" => ["srl", "ushr", "srli"],
                        _ => ["and", "bic", "or"],
                    };
                    assert!(
                        name.iter().any(|n| listing.contains(n)),
                        "{tag}: no {name:?} in\n{listing}"
                    );
                }
            }
        }
    }
    Ok(())
}

/// AArch64: the operations' constants are in the constant pool, after the program's: one load each,
/// nothing built in a general register. A kernel without them keeps the program's pool.
#[cfg(feature = "disasm")]
#[test]
fn aarch64_constants_in_the_pool() -> Result<()> {
    use symjit::disasm::DisassemblerOptions;
    let mut c = Config::from_name("arm", base_config().opt)?;
    c.set_symbolica(false);
    c.set_simd(true);
    let x = var("x");
    let f = &(&x.floor() * &symjit::Expr::from(7.25)) + &symjit::Expr::from(1.375);
    let model = Compiler::with_config(c.clone()).compile(&[x], &[f])?;
    let opts = DisassemblerOptions::new().asm(true);
    let mut plain = Application::from_json(&model.to_json()?, &c)?;
    for kind in ["scalar", "simd", "fast"] {
        let count = |s: &str| s.lines().filter(|l| l.starts_with(".L_const_")).count();
        let before = count(&plain.disassemble(kind, &opts)?);
        for (op, _) in OPS {
            let mut app = Application::from_json(&replaced(&model, op, 1, None)?, &c)?;
            let listing = app.disassemble(kind, &opts)?;
            for built in ["movk", "dup v31", "fmov d31, x"] {
                assert!(!listing.contains(built), "{op} {kind}: {built}\n{listing}");
            }
            assert_eq!(count(&listing), before + 4, "{op} {kind}\n{listing}");
        }
    }
    Ok(())
}

/// AArch64, `dag`: a fused multiply-add whose addend is read again does not go to a factor's
/// register, which `fmla` could reach only through the scratch register v29
#[cfg(feature = "disasm")]
#[test]
fn aarch64_fused_operations_spare_their_factors() -> Result<()> {
    use symjit::disasm::DisassemblerOptions;
    let mut c = Config::from_name("arm;dag=true", base_config().opt)?;
    c.set_symbolica(false);
    c.set_simd(true);
    c.set_opt_level(2);
    let (x, y, z) = (var("x"), var("y"), var("z"));
    // the factor x / y is not read again, the addend z is
    let q = &(&(&(&x / &y) * &x) + &z) / &z;
    let mut app = Compiler::with_config(c).compile(&[x, y, z], &[q])?;
    let listing = app.disassemble("simd", &DisassemblerOptions::new().asm(true))?;
    assert!(listing.contains("fmla"), "{listing}");
    assert!(!listing.contains("v29"), "{listing}");
    Ok(())
}
