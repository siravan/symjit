//! A configuration passed by the caller is the only one in effect: symjit's empty MIRs and
//! builders take `Config::builtin()`, not `Config::default()`, which reads `$SYMJIT_TOML` or
//! `./symjit.toml` (before 2.29.5, every Composer compile and every load read the file and
//! could print a warning about it). Its own test binary: it points `SYMJIT_TOML` at a file
//! with `ty = "bytecode"`.
use symjit::backend::Mir;
use symjit::Config;

#[test]
fn only_default_reads_the_file() {
    let dir = std::env::temp_dir().join(format!("symjit-toml-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("symjit.toml");
    std::fs::write(&path, "ty = \"bytecode\"\n").unwrap();
    // SAFETY: the only test of this binary: no other thread reads the environment.
    unsafe { std::env::set_var("SYMJIT_TOML", &path) };

    assert!(Config::default().is_bytecode());
    assert!(!Config::builtin().is_bytecode());
    assert!(!Mir::default().config.is_bytecode());
    assert_eq!(Mir::default().config.opt, Config::builtin().opt);
    std::fs::remove_dir_all(&dir).unwrap();
}
