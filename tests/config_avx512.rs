//! The extended option `avx512` (`ty = "amd;avx512=true"`): x86-64 code for a CPU with AVX, FMA and
//! AVX-512F, whatever the host's, e.g. to make the AVX-512 kernel's wide MIR (`json-wide`) on
//! another host. The code runs only where the CPU has these features (`Config::runs_on_host`).
mod common;
use common::base_config;

use anyhow::Result;
use symjit::{Composer, Config, Slot, Translator};

fn host_has_avx512() -> bool {
    #[cfg(target_arch = "x86_64")]
    return is_x86_feature_detected!("avx")
        && is_x86_feature_detected!("fma")
        && is_x86_feature_detected!("avx512f");
    #[cfg(not(target_arch = "x86_64"))]
    return false;
}

#[test]
fn assumes_the_features() -> Result<()> {
    let mut config = Config::from_name("amd;avx512=true", 0)?;
    config.set_simd(true);
    config.enable_simd512(true);
    assert!(config.avx512());
    assert!(config.has_avx() && !config.is_sse());
    assert!(config.use_simd() && config.use_simd512());
    config.set_promote(true);
    assert!(config.wants_wide_mir());
    assert_eq!(config.runs_on_host(), host_has_avx512());

    // off by default: the host's features
    let config = Config::from_name("amd", 0)?;
    assert!(!config.avx512());
    assert!(config.runs_on_host());
    Ok(())
}

#[test]
fn x86_only() -> Result<()> {
    // no effect on the other architectures' code, which runs where it always did
    for ty in [
        "arm;avx512=true",
        "riscv;avx512=true",
        "bytecode;avx512=true",
    ] {
        let config = Config::from_name(ty, 0)?;
        assert!(config.avx512());
        assert!(!config.has_avx());
        assert!(config.runs_on_host());
    }
    Ok(())
}

#[test]
fn the_kernels_run_on_an_avx512_host() -> Result<()> {
    if !host_has_avx512() || !cfg!(target_arch = "x86_64") {
        return Ok(());
    }
    let mut config = base_config();
    config.set_complex(false);
    config.set_option("avx512", "true")?;
    config.set_option("dag", "true")?;
    config.set_simd(true);
    config.enable_simd512(true);
    let mut t = Translator::new(config);
    t.set_num_params(2);
    t.append_add(&Slot::Out(0), &[Slot::Param(0), Slot::Param(1)], 0)?;
    let app = t.compile()?;
    assert!(app.config.avx512());
    let mut outs = [0.0];
    app.evaluate(&[1.5, 2.0], &mut outs);
    assert_eq!(outs[0], 3.5);
    Ok(())
}
