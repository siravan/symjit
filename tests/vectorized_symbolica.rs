//! `Application::exec_vectorized` on an application in the Symbolica convention (`symbolica`, the
//! default): its kernels read a row index of 0 as a direct call, so the indirect calls of the
//! sympy convention passed them a null memory pointer (a segfault whenever a SIMD kernel existed)
//! and the wrong layout for the other rows.
mod common;
use common::base_config;

use anyhow::Result;
use symjit::{var, Compiler, Matrix};

#[test]
fn exec_vectorized_in_the_symbolica_convention() -> Result<()> {
    let (x, y) = (var("x"), var("y"));
    let f = &(&(&x * &y) + &x.sin()) - &(&y / &(&x + &symjit::int(1)));
    let g = &(&x - &y) * &(&x + &symjit::double(0.5));
    for (simd, simd512) in [(false, false), (true, false), (true, true)] {
        let mut config = base_config();
        config.set_symbolica(true);
        config.set_simd(simd);
        config.enable_simd512(simd512);
        let mut app = Compiler::with_config(config)
            .compile(&[x.clone(), y.clone()], &[f.clone(), g.clone()])?;

        let n = 13;
        let xs: Vec<f64> = (0..n).map(|k| 0.25 + 0.3 * k as f64).collect();
        let ys: Vec<f64> = (0..n).map(|k| -1.0 + 0.17 * k as f64).collect();
        let want: Vec<Vec<f64>> = (0..n).map(|k| app.call(&[xs[k], ys[k]])).collect();
        let check = |out: &[f64], what: &str| {
            for k in 0..n {
                assert_eq!(
                    out[k].to_bits(),
                    want[k][0].to_bits(),
                    "{what}: simd {simd}, point {k}, f"
                );
                assert_eq!(
                    out[n + k].to_bits(),
                    want[k][1].to_bits(),
                    "{what}: simd {simd}, point {k}, g"
                );
            }
        };
        let mut buf: Vec<f64> = xs.iter().chain(ys.iter()).copied().collect();

        let mut out = vec![0.0; 2 * n];
        {
            let mut states = Matrix::from_buf(&mut buf, 2, n);
            let mut obs = Matrix::from_buf(&mut out, 2, n);
            app.exec_vectorized(&mut states, &mut obs);
        }
        check(&out, "Application");

        // the sealed application (`Applet::exec_vectorized`) likewise
        app.prepare_simd();
        let mut applet = app.seal()?;
        let mut out = vec![0.0; 2 * n];
        {
            let mut states = Matrix::from_buf(&mut buf, 2, n);
            let mut obs = Matrix::from_buf(&mut out, 2, n);
            applet.exec_vectorized(&mut states, &mut obs);
        }
        check(&out, "Applet");
    }
    Ok(())
}
