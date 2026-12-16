//! A loaded MIR may use registers that only some of the generators can encode (pacrunner's
//! hand-made AVX-512 kernels use xmm16-31). A generator must refuse such a MIR, not encode another
//! register in its place (VEX keeps the low 4 bits of a register number: Gen(17), xmm19, became
//! xmm3, Gen(1)'s, and the scalar and AVX2 kernels computed wrong values without an error).
mod common;
use common::base_config;

use anyhow::Result;
use symjit::{var, Application, Compiled, Compiler, Config, Matrix};

fn renamed(json: &str, from: u64, to: u64) -> String {
    fn walk(v: &mut serde_json::Value, from: u64, to: u64) {
        match v {
            serde_json::Value::Object(m) => {
                if m.len() == 1 && m.get("Gen").and_then(|g| g.as_u64()) == Some(from) {
                    m.insert("Gen".into(), to.into());
                } else {
                    m.values_mut().for_each(|x| walk(x, from, to));
                }
            }
            serde_json::Value::Array(a) => a.iter_mut().for_each(|x| walk(x, from, to)),
            _ => {}
        }
    }
    let mut v: serde_json::Value = serde_json::from_str(json).unwrap();
    walk(&mut v["mir"]["code"], from, to);
    v.to_string()
}

fn app() -> Result<(Application, Config)> {
    let (x, y) = (var("x"), var("y"));
    let f = &(&(&x * &y) + &x.sin()) - &(&y / &(&x + &symjit::int(1)));
    let config = base_config();
    let app = Compiler::with_config(config.clone()).compile(&[x, y], &[f])?;
    Ok((app, config))
}

fn max_gen(json: &str) -> u64 {
    json.split("\"Gen\":")
        .skip(1)
        .map(|s| s.split(|c: char| !c.is_ascii_digit()).next().unwrap().parse::<u64>().unwrap())
        .max()
        .unwrap()
}

#[test]
fn registers_beyond_the_scalar_generator() -> Result<()> {
    let (mut app, config) = app()?;
    let want = app.call(&[1.5, -0.75]);
    let json = app.to_json()?;
    let m = max_gen(&json);
    assert!(m < 14, "Gen({m})");

    if cfg!(target_arch = "x86_64") {
        // Gen(17) is xmm19: only EVEX (the AVX-512 kernel) encodes it; the scalar calls run
        // through the bytecode
        let mut loaded = Application::from_json(&renamed(&json, m, 17), &config)?;
        assert!(loaded.compiled.is_none(), "a scalar kernel with xmm19");
        assert_eq!(loaded.call(&[1.5, -0.75]), want);
        loaded.prepare_simd();
        if let Some(simd) = &loaded.compiled_simd {
            assert_eq!(simd.count_lanes(), 8, "an AVX2 kernel with ymm19");
        }

        // vectorized: the SIMD kernel (if any) on 8 points, the bytecode on the other 5
        let n = 13;
        let xs: Vec<f64> = (0..n).map(|k| 0.25 + 0.3 * k as f64).collect();
        let ys: Vec<f64> = (0..n).map(|k| -1.0 + 0.17 * k as f64).collect();
        let mut buf: Vec<f64> = xs.iter().chain(ys.iter()).copied().collect();
        let mut out = vec![0.0; n];
        {
            let mut states = Matrix::from_buf(&mut buf, 2, n);
            let mut obs = Matrix::from_buf(&mut out, 1, n);
            loaded.exec_vectorized(&mut states, &mut obs);
        }
        for k in 0..n {
            assert_eq!(out[k], app.call(&[xs[k], ys[k]])[0], "point {k}");
        }
        // Gen(30) is beyond xmm31
        assert!(Application::from_json(&renamed(&json, m, 30), &config).is_err());
    } else if cfg!(target_arch = "aarch64") || cfg!(target_arch = "riscv64") {
        // Gen(27) to Gen(29) are the scratch registers, Gen(30), Gen(31) Ret and Temp
        let loaded = Application::from_json(&renamed(&json, m, 26), &config);
        assert!(loaded.is_ok(), "{:?}", loaded.err());
        for g in 27..32 {
            assert!(
                Application::from_json(&renamed(&json, m, g), &config).is_err(),
                "Gen({g}) loaded"
            );
        }
    }
    Ok(())
}
