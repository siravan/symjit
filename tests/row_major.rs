//! The SIMD kernels' row-major entry: the Symbolica convention with a nonzero third argument,
//! which `evaluate_matrix` of f64 rows uses. The prologue gathers each parameter's lanes from the
//! caller's rows, and the epilogue scatters each output's lanes back (`prologue_symbolica` and
//! `epilogue_symbolica` of `amd/vector.rs`, `amd/vector_f64x8.rs` and `arm/vector.rs`): one
//! parameter or output uses the caller's memory directly, the others go two at a time with an odd
//! one last, and ARM loops from 16. Checked against the scalar kernel row by row, bit for bit, for
//! these widths, with rows that are not a multiple of the lanes and data that is not 16-byte
//! aligned. The f32 twins of these kernels refuse the entry: they return -1.
#![cfg(not(target_arch = "riscv64"))]
mod common;
use common::base_config;

use anyhow::Result;
use symjit::backend::MachineCode;
use symjit::{var, Application, Compiled, Compiler, Config, Expr, F32Kernel};

/// the widths the copies treat apart
const WIDTHS: [u32; 11] = [1, 2, 3, 4, 5, 7, 8, 15, 16, 17, 33];

/// 8 k + 3 rows: every kernel (2, 4 or 8 lanes) has a tail
const ROWS: usize = 43;

/// `co` outputs of `cp` parameters, each output a different mix of two of them
fn compile(cp: u32, co: u32, config: &Config) -> Result<Application> {
    let params: Vec<Expr> = (0..cp).map(|k| var(&format!("p{k}"))).collect();
    let outs: Vec<Expr> = (0..co)
        .map(|i| {
            let a = &params[((7 * i + 3) % cp) as usize];
            let b = &params[((3 * i) % cp) as usize];
            &(&(a * &Expr::from(i as f64 + 2.0)) + b) - &Expr::from(i as f64)
        })
        .collect();
    Compiler::with_config(config.clone()).compile_params(&[], &outs, &params)
}

fn configs() -> Vec<(Config, &'static str)> {
    let mut c = base_config();
    c.set_simd(true);
    // no fused operations: the scalar and SIMD kernels give the same bits
    c.set_fastmath(false);
    let mut out = vec![(c.clone(), "simd")];
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512dq") {
        c.enable_simd512(true);
        out.push((c, "simd512"));
    }
    out
}

/// parameter k of row j
fn value(j: usize, k: usize) -> f64 {
    (j * 131 + k * 17) as f64 * 0.25 - 100.0 + k as f64 / 1024.0
}

#[test]
fn rows_in_the_callers_order() -> Result<()> {
    for (config, tag) in configs() {
        for cp in WIDTHS {
            for co in WIDTHS {
                let (p, o) = (cp as usize, co as usize);
                let mut app = compile(cp, co, &config)?;
                app.prepare_simd();
                assert!(app.compiled_simd.is_some(), "{tag}: no SIMD kernel");
                let app = app.seal()?;

                // one element in front: 8-byte aligned, not 16
                let mut args = vec![0.0; 1 + ROWS * p];
                for j in 0..ROWS {
                    for k in 0..p {
                        args[1 + j * p + k] = value(j, k);
                    }
                }
                let guard = 12345.0;
                let mut outs = vec![guard; 1 + ROWS * o + 8];
                app.evaluate_matrix(&args[1..], &mut outs[1..1 + ROWS * o], ROWS);

                let mut want = vec![0.0; o];
                for j in 0..ROWS {
                    app.evaluate(&args[1 + j * p..1 + (j + 1) * p], &mut want);
                    for i in 0..o {
                        let got = outs[1 + j * o + i];
                        assert_eq!(
                            got.to_bits(),
                            want[i].to_bits(),
                            "{tag}, {cp} parameters, {co} outputs: row {j}, output {i}: {got}, not {}",
                            want[i]
                        );
                    }
                }
                assert_eq!(
                    outs[0], guard,
                    "{tag}, {cp} → {co}: written before the outputs"
                );
                assert!(
                    outs[1 + ROWS * o..].iter().all(|v| *v == guard),
                    "{tag}, {cp} → {co}: written past the outputs"
                );
            }
        }
    }
    Ok(())
}

type Kernel = fn(*mut f64, *const f64, usize, *const f64) -> i32;

#[test]
fn f32_kernels_refuse_rows() -> Result<()> {
    let arch = if cfg!(target_arch = "x86_64") {
        "x86_64"
    } else {
        "aarch64"
    };
    for (config, tag) in configs() {
        for (cp, co) in [(1, 1), (1, 3), (2, 1), (3, 5), (17, 16), (33, 33)] {
            let mut app = compile(cp, co, &config)?;
            let code = app.downgrade_f32(F32Kernel::Simd)?;
            let lanes = 2 * app.compiled_simd.as_ref().unwrap().count_lanes();
            let m: MachineCode<f64> = MachineCode::new(arch, code, Vec::new(), false, lanes, false);
            let f: Kernel = unsafe { std::mem::transmute(m.func()) };
            // packed f32 columns, large enough for either call
            let args = vec![0.5f64; 64 * cp as usize];
            let mut outs = vec![0.0f64; 64 * co as usize];
            let before = outs.clone();
            let r = f(outs.as_mut_ptr(), std::ptr::null(), 1, args.as_ptr());
            assert_eq!(r, -1, "{tag}, {cp} → {co}: the f32 kernel ran rows");
            assert_eq!(outs, before, "{tag}, {cp} → {co}: the refused call wrote");
            // the direct call (index 0) still runs
            assert_eq!(f(outs.as_mut_ptr(), std::ptr::null(), 0, args.as_ptr()), 0);
        }
    }
    Ok(())
}
