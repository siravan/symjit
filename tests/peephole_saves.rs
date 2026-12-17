//! The MIR peephole must not store a value twice. `fuse_save3` pushed `Save` before testing its
//! pattern: on `Save; Load; Save` that did not match, the caller pushed it again (940 adjacent
//! duplicate stores in pacrunner's 42 fragments at opt_level 1, mostly IfElse masks).
mod common;
use common::base_config;

use anyhow::Result;
use symjit::{var, Compiler};

fn duplicate_saves(json: &str) -> usize {
    let v: serde_json::Value = serde_json::from_str(json).unwrap();
    let code = v["mir"]["code"].as_array().unwrap();
    code.windows(2)
        .filter(|w| w[0].get("Save").is_some() && w[0] == w[1])
        .count()
}

#[test]
fn no_duplicate_saves() -> Result<()> {
    let (x, y, z) = (var("x"), var("y"), var("z"));
    let r = (&x - &y).abs().sqrt();
    let c = x.gt(&y);
    let outs = [
        &(&r * &z) + &r,
        r.clone(),
        &c.ifelse(&(&r * &z), &(&r / &x)) + &r,
        r.clone(),
    ];
    let want: Vec<f64> = {
        let mut config = base_config();
        config.set_opt_level(0);
        let mut app =
            Compiler::with_config(config).compile(&[x.clone(), y.clone(), z.clone()], &outs)?;
        app.call(&[1.25, -0.5, 2.0])
    };
    for opt in 1..=3 {
        let mut config = base_config();
        config.set_opt_level(opt);
        let mut app =
            Compiler::with_config(config).compile(&[x.clone(), y.clone(), z.clone()], &outs)?;
        assert_eq!(duplicate_saves(&app.to_json()?), 0, "opt_level {opt}");
        assert_eq!(app.call(&[1.25, -0.5, 2.0]), want, "opt_level {opt}");
    }
    Ok(())
}
