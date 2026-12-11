//! `Config::opt_ext`, the second option bitmap (64 bits, 2.29.5): saved in `.sjb` files from
//! version 5 and in the JSON configuration, 0 for older files. No option uses it yet.
mod common;
use common::base_config;

use anyhow::Result;
use symjit::{Application, Composer, Config, Slot, Storage, Translator};

fn app(opt_ext: u64) -> Result<Application> {
    let mut config = base_config();
    config.set_complex(false);
    config.opt_ext = opt_ext;
    let mut t = Translator::new(config);
    t.set_num_params(2);
    t.append_add(&Slot::Out(0), &[Slot::Param(0), Slot::Param(1)], 0)?;
    t.compile()
}

fn load(bytes: &[u8]) -> Result<Application> {
    Application::load(&mut &bytes[..], &base_config())
}

const BITS: u64 = 0x8000_0000_0000_0001;

#[test]
fn the_default_is_empty() {
    assert_eq!(base_config().opt_ext, 0);
    assert_eq!(Config::default().opt_ext, 0);
}

#[test]
fn sjb_keeps_the_extended_options() -> Result<()> {
    let mut bytes = Vec::new();
    app(BITS)?.save(&mut bytes)?;
    let back = load(&bytes)?;
    assert_eq!(back.config.opt_ext, BITS);
    let mut outs = [0.0];
    back.evaluate(&[1.5, 2.0], &mut outs);
    assert_eq!(outs[0], 3.5);
    Ok(())
}

#[test]
fn json_keeps_the_extended_options() -> Result<()> {
    let text = app(BITS)?.to_json()?;
    let v: serde_json::Value = serde_json::from_str(&text)?;
    assert_eq!(v["program"]["config"]["options"]["opt_ext"], BITS);
    assert_eq!(
        Application::from_json(&text, &base_config())?
            .config
            .opt_ext,
        BITS
    );

    // not written when 0, and read as 0 when missing (format 1 files)
    let text = app(0)?.to_json()?;
    let v: serde_json::Value = serde_json::from_str(&text)?;
    assert!(v["program"]["config"]["options"].get("opt_ext").is_none());
    assert_eq!(
        Application::from_json(&text, &base_config())?
            .config
            .opt_ext,
        0
    );
    Ok(())
}
