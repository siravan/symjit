//! The disassembler (cargo feature `disasm`; `cargo test --features disasm --test disasm`): models
//! built with symjit's Rust API are compiled for RISC-V, AArch64 and x86-64 on any host (the code is
//! never run; x86-64 kernels use the CPU's features: AVX and AVX-512 where the host has them, SSE
//! elsewhere), and their listings checked: every instruction before the data area decodes, labels
//! and label references are named, and where the binutils are installed (`riscv64-linux-gnu-as`,
//! `aarch64-linux-gnu-as`, `x86_64-linux-gnu-as`, or the host's own, with `ld` and `objcopy`) the
//! listing assembles and links at address 0 to the kernel's bytes. Kernels without labels (raw
//! bytes) must find the same data area as `@data`. (From symjit-utils' `tests/sjb2asm.rs`.)
#![cfg(feature = "disasm")]

use std::path::{Path, PathBuf};
use std::process::Command;

use symjit::backend::MachineCode;
use symjit::disasm;
use symjit::DisassemblerOptions;
use symjit::{Application, Compiled, Complex, Composer, Config, F32Kernel, Slot, Translator};

fn dir(name: &str) -> PathBuf {
    let d = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("disasm")
        .join(name);
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// symjit's defaults (`tests/symjit.toml` of symjit) for the target `ty`
fn config_for(ty: &str, complex: bool) -> Config {
    let mut config = Config::from_name(ty, 0).unwrap();
    config.set_simd(true);
    config.set_cse(true);
    config.set_fastmath(true);
    config.set_opt_level(2);
    config.set_complex(complex);
    config
}

/// out0 = p0 ? p0 p1 : p1 + 7.5;  out1 = exp(p0) + 1e6 p1
fn compile_real(config: Config) -> Application {
    let mut t = Translator::new(config);
    t.set_num_params(2);
    let (p0, p1) = (Slot::Param(0), Slot::Param(1));
    let c75 = t.append_constant(Complex::new(7.5, 0.0)).unwrap();
    let c1e6 = t.append_constant(Complex::new(1e6, 0.0)).unwrap();

    t.append_if_else(&p0, 0).unwrap();
    t.append_mul(&Slot::Temp(1), &[p0, p1], 0).unwrap();
    t.append_goto(1).unwrap();
    t.append_label(0).unwrap();
    t.append_add(&Slot::Temp(2), &[p1, Slot::Const(c75)], 0)
        .unwrap();
    t.append_label(1).unwrap();
    t.append_join(&Slot::Out(0), &p0, &Slot::Temp(1), &Slot::Temp(2))
        .unwrap();

    t.append_fun(&Slot::Temp(3), "exp", &[p0], false).unwrap();
    t.append_mul(&Slot::Temp(4), &[p1, Slot::Const(c1e6)], 0)
        .unwrap();
    t.append_add(&Slot::Out(1), &[Slot::Temp(3), Slot::Temp(4)], 0)
        .unwrap();
    t.compile().unwrap()
}

/// exp(s0) + 7.5 s1 of two states: one output and no parameters, so it has a fast kernel
fn compile_one(config: Config) -> Application {
    let mut config = config;
    config.set_symbolica(false);
    let (x, y) = (symjit::var("x"), symjit::var("y"));
    let f = &x.exp() + &(&symjit::Expr::from(7.5) * &y);
    symjit::Compiler::with_config(config)
        .compile(&[x, y], &[f])
        .unwrap()
}

/// out = exp(p0 (0.2 + 0.3i)) + p1^-3 + p199 (complex; a parameter far from the base)
fn compile_complex(config: Config) -> Application {
    let mut t = Translator::new(config);
    t.set_num_params(200);
    let ca = t.append_constant(Complex::new(0.2, 0.3)).unwrap();
    t.append_mul(&Slot::Temp(0), &[Slot::Param(0), Slot::Const(ca)], 0)
        .unwrap();
    t.append_fun(&Slot::Temp(1), "exp", &[Slot::Temp(0)], false)
        .unwrap();
    t.append_pow(&Slot::Temp(2), &Slot::Param(1), -3, false)
        .unwrap();
    t.append_add(
        &Slot::Out(0),
        &[Slot::Temp(1), Slot::Temp(2), Slot::Param(199)],
        0,
    )
    .unwrap();
    t.compile().unwrap()
}

/// the assembly form
fn asm() -> DisassemblerOptions {
    DisassemblerOptions::new().asm(true)
}

/// the kinds of kernel the decoders' architecture has
fn kinds(arch: &str) -> &'static [&'static str] {
    if arch == "riscv64" {
        &["scalar", "fast"]
    } else {
        &["scalar", "simd", "fast"]
    }
}

/// the machine code of a kernel, compiled if it is lazy (simd, fast)
fn kernel<'a>(app: &'a mut Application, kind: &str) -> Option<&'a MachineCode<f64>> {
    match kind {
        "scalar" => app.compiled.as_ref(),
        "simd" => {
            app.prepare_simd();
            app.compiled_simd.as_ref()
        }
        _ => {
            app.prepare_fast();
            app.compiled_fast.as_ref()
        }
    }
    .filter(|c| c.size > 0)
}

/// the listing of raw kernel bytes: the data area where `disasm::data_start` finds it
fn disassemble_raw(code: &[u8], arch: &str, kind: &str) -> String {
    let data = disasm::data_start(arch, code).unwrap();
    let labels = if data < code.len() {
        vec![(data, "@data".to_string())]
    } else {
        Vec::new()
    };
    disasm::listing(arch, kind, code, &labels, &asm()).unwrap()
}

/// the instruction lines of the assembly form before the data area
fn code_lines(listing: &str) -> Vec<&str> {
    listing
        .lines()
        .take_while(|l| !l.starts_with(".L_data:"))
        .filter(|l| l.starts_with('\t') && !l.trim_start().starts_with('.'))
        .collect()
}

/// every instruction before the data area decodes (no raw words, no addresses)
fn check_decoded(listing: &str, ctx: &str) {
    for line in listing.lines().take_while(|l| !l.starts_with(".L_data:")) {
        assert!(
            !line.contains(".word") && !line.contains(".inst") && !line.contains(".byte"),
            "undecoded: {line}\n{ctx}"
        );
        assert!(!line.contains(" <"), "an address: {line}\n{ctx}");
    }
}

fn check_asm(listing: &str, arch: &str, kind: &str, consts: bool) {
    let ctx = format!("{arch} {kind}:\n{listing}");
    assert!(listing.contains(&format!("kernel, {arch},")), "{ctx}");
    let mut lines = vec![
        format!("\t.globl symjit_{kind}"),
        format!("symjit_{kind}:"),
        ".L_data:".to_string(),
    ];
    // the fast kernel does not call itself
    if kind != "fast" {
        lines.push(".L_self:".to_string());
    }
    for line in lines {
        assert!(listing.lines().any(|l| *l == line), "no {line}: {ctx}");
    }
    let code = code_lines(listing);
    assert!(code.len() > 10, "{ctx}");
    check_decoded(listing, &ctx);
    assert!(code.iter().any(|l| l.trim() == "ret"), "{ctx}");
    if consts {
        // the constant pool as .quads under their labels
        assert!(listing.contains("\n.L_const_0_:\n\t.quad 0x"), "{ctx}");
    }
}

/// the binutils of `arch`, if installed: as, ld, objcopy
fn binutils(arch: &str) -> Option<[String; 3]> {
    let triple = match arch {
        "riscv64" => "riscv64-linux-gnu",
        "aarch64" => "aarch64-linux-gnu",
        "x86_64" => "x86_64-linux-gnu",
        _ => return None,
    };
    let native = cfg!(target_os = "linux") && std::env::consts::ARCH == arch;
    for prefix in [format!("{}-", triple), String::new()] {
        if prefix.is_empty() && !native {
            continue;
        }
        let tools = [
            format!("{}as", prefix),
            format!("{}ld", prefix),
            format!("{}objcopy", prefix),
        ];
        let ok = tools.iter().all(|t| {
            Command::new(t)
                .arg("--version")
                .output()
                .map(|o| o.status.success())
                .unwrap_or(false)
        });
        if ok {
            return Some(tools);
        }
    }
    None
}

fn run(cmd: &str, args: &[&str], dir: &Path) {
    let out = Command::new(cmd)
        .args(args)
        .current_dir(dir)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{} {:?}:\n{}",
        cmd,
        args,
        String::from_utf8_lossy(&out.stderr)
    );
}

/// assembles and links the listing at address 0 and compares its bytes with `expected`;
/// false if the binutils are not installed
fn assembles_to(listing: &str, arch: &str, kind: &str, expected: &[u8], dir: &Path) -> bool {
    let Some([asm, ld, objcopy]) = binutils(arch) else {
        eprintln!("no binutils for {arch}: the listing is not assembled");
        return false;
    };
    std::fs::write(dir.join("k.s"), listing).unwrap();
    run(&asm, &["-o", "k.o", "k.s"], dir);
    let entry = format!("symjit_{}", kind);
    run(&ld, &["-Ttext=0", "-e", &entry, "-o", "k.elf", "k.o"], dir);
    run(
        &objcopy,
        &["-O", "binary", "-j", ".text", "k.elf", "k.bin"],
        dir,
    );
    let mut got = std::fs::read(dir.join("k.bin")).unwrap();

    // the assembler may pad the section to its alignment (RISC-V with nops) after the kernel
    if got.len() > expected.len() && got.len() - expected.len() < 16 {
        got.truncate(expected.len());
    }

    if got != expected {
        let first = got
            .iter()
            .zip(expected)
            .position(|(a, b)| a != b)
            .unwrap_or(got.len().min(expected.len()));
        panic!(
            "{arch} {kind}: {} bytes assembled, {} expected; first difference at 0x{:x}\n{listing}",
            got.len(),
            expected.len(),
            first
        );
    }
    true
}

/// the offset of the label `@data` of a kernel
fn data_label(labels: &[(usize, String)]) -> Option<usize> {
    labels.iter().find(|(_, n)| n == "@data").map(|(o, _)| *o)
}

/// every kernel of `app` that `arch` has, in process: the assembly form decodes and assembles
/// back, the hex form covers the kernel, and the raw bytes find `@data` again
fn check_kernels(mut app: Application, arch: &str, name: &str, consts: bool) -> usize {
    let mut checked = 0;
    for kind in kinds(arch) {
        let kind = *kind;
        let Some(code) = kernel(&mut app, kind) else {
            assert!(kind != "scalar", "{name}: no scalar kernel for {arch}");
            continue;
        };
        let (bytes, labels) = (code.dumps(), code.labels().to_vec());
        let listing = disasm::listing(arch, kind, &bytes, &labels, &asm()).unwrap();
        check_asm(&listing, arch, kind, consts);
        let d = dir(&format!("{name}-{arch}-{kind}"));
        assembles_to(&listing, arch, kind, &bytes, &d);

        let hex =
            disasm::listing(arch, kind, &bytes, &labels, &DisassemblerOptions::new()).unwrap();
        assert!(hex.contains("\n@data:\n"), "{hex}");
        assert!(hex.contains(&format!("{} bytes", bytes.len())), "{hex}");
        assert!(hex.lines().any(|l| l.starts_with("       0:  ")), "{hex}");

        // without labels: the data area found from the code is `@data`
        let data = data_label(&labels).unwrap();
        assert_eq!(
            disasm::data_start(arch, &bytes).unwrap(),
            data,
            "{name} {arch} {kind}"
        );
        let raw = disassemble_raw(&bytes, arch, kind);
        check_decoded(&raw, &format!("{name} {arch} {kind} raw:\n{raw}"));
        assembles_to(&raw, arch, kind, &bytes, &d);
        checked += 1;
    }
    checked
}

/// the application as its JSON, compiled again for `ty` (written into the JSON: a loaded
/// application is compiled for the target its file names)
fn reloaded(app: &Application, ty: &str) -> Application {
    let mut value: serde_json::Value = serde_json::from_str(&app.to_json().unwrap()).unwrap();
    value["program"]["config"]["ty"] = serde_json::Value::String(ty.to_string());
    Application::from_json(&value.to_string(), &Config::from_name("native", 0).unwrap()).unwrap()
}

#[test]
fn riscv_kernels() {
    let app = compile_real(config_for("riscv", false));
    let mut app = app;
    let listing = app.disassemble("scalar", &asm()).unwrap();
    // branches name their labels, label references show the constant they load
    assert!(listing.contains(", .L_main\n"), "{listing}");
    assert!(listing.contains("# .L_const_0_ = 7.5"), "{listing}");
    assert!(listing.contains("# .L_func_exp_\n"), "{listing}");
    assert_eq!(check_kernels(app, "riscv64", "real", true), 1);
    assert_eq!(
        check_kernels(
            compile_one(config_for("riscv", false)),
            "riscv64",
            "one",
            true
        ),
        2
    );
    check_kernels(
        compile_complex(config_for("riscv", true)),
        "riscv64",
        "complex",
        true,
    );
}

#[test]
fn arm_kernels() {
    let app = compile_real(config_for("arm", false));
    let mut app = app;
    let listing = app.disassemble("scalar", &asm()).unwrap();
    // the constants' base register (symjit 2.29.5: x25, then `ldr dN, [x25, #ofs]`)
    assert!(listing.contains("\tadrp x25, .L_const_0_\n"), "{listing}");
    assert!(
        listing.contains("\tadd x25, x25, #:lo12:.L_const_0_"),
        "{listing}"
    );
    assert!(listing.contains("// .L_const_0_ = 7.5"), "{listing}");
    assert_eq!(check_kernels(app, "aarch64", "real", true), 2);
    assert_eq!(
        check_kernels(
            compile_one(config_for("arm", false)),
            "aarch64",
            "one",
            true
        ),
        3
    );
    check_kernels(
        compile_complex(config_for("arm", true)),
        "aarch64",
        "complex",
        true,
    );
    // complex numbers lowered to real pairs (the real generators)
    let mut config = config_for("arm", true);
    config.set_fast_complex(false);
    check_kernels(compile_complex(config), "aarch64", "complexified", true);
}

#[test]
fn x86_kernels() {
    let app = compile_real(config_for("amd", false));
    let mut app = app;
    let listing = app.disassemble("scalar", &asm()).unwrap();
    assert!(listing.contains("\t.intel_syntax noprefix\n"), "{listing}");
    assert!(listing.contains("[rip+.L_const_0_]"), "{listing}");
    assert!(listing.contains("# .L_const_0_ = 7.5"), "{listing}");
    check_kernels(app, "x86_64", "real", true);
    check_kernels(compile_one(config_for("amd", false)), "x86_64", "one", true);
    check_kernels(
        compile_complex(config_for("amd", true)),
        "x86_64",
        "complex",
        true,
    );
    let mut config = config_for("amd", true);
    config.set_fast_complex(false);
    check_kernels(compile_complex(config), "x86_64", "complexified", true);
}

#[test]
fn x86_sse_and_avx512_kernels() {
    check_kernels(
        compile_real(config_for("amd-sse", false)),
        "x86_64",
        "sse-real",
        true,
    );
    check_kernels(
        compile_complex(config_for("amd-sse", true)),
        "x86_64",
        "sse-complex",
        true,
    );
    // AVX-512 kernels where the host has AVX-512 (else the AVX or SSE ones)
    let mut config = config_for("amd", false);
    config.enable_simd512(true);
    check_kernels(compile_real(config), "x86_64", "avx512-real", true);
    let mut config = config_for("amd", true);
    config.enable_simd512(true);
    check_kernels(compile_complex(config), "x86_64", "avx512-complex", true);
}

#[test]
fn the_target_is_chosen_by_ty() {
    // one application, saved for the host, compiled for each architecture
    let app = compile_real(config_for("native", false));
    for (ty, arch) in [("riscv", "riscv64"), ("arm", "aarch64"), ("amd", "x86_64")] {
        let other = reloaded(&app, ty);
        check_kernels(other, arch, &format!("reloaded-{ty}"), true);
    }
}

#[test]
fn dump_writes_the_listing() {
    let mut app = compile_one(config_for("native", false));
    let d = dir("dump");
    for (what, first) in [
        ("asm-scalar", "# symjit scalar kernel"),
        ("listing-scalar", "# symjit scalar kernel"),
    ] {
        let path = d.join(what);
        assert!(app.dump(path.to_str().unwrap(), what), "{what}");
        let text = std::fs::read_to_string(&path).unwrap();
        // the comment marker: `//` on AArch64, `#` on x86-64 and RISC-V
        let first = if cfg!(target_arch = "aarch64") {
            first.replacen('#', "//", 1)
        } else {
            first.to_string()
        };
        assert!(text.starts_with(&first), "{what}: {text}");
    }
    assert_eq!(
        app.disassemble("scalar", &asm()).unwrap(),
        std::fs::read_to_string(d.join("asm-scalar")).unwrap()
    );
    assert!(app.disassemble("vector", &asm()).is_err());
    assert!(!app.dump(d.join("x").to_str().unwrap(), "asm-vector"));
}

/// the offset of a label
fn label(labels: &[(usize, String)], name: &str) -> usize {
    labels.iter().find(|(_, n)| n == name).unwrap().0
}

/// the rows of a hex listing: (offset, bytes); x86 rows are the bytes, AArch64 and RISC-V rows
/// the instruction words (little-endian in memory)
fn hex_rows(listing: &str, arch: &str) -> Vec<(usize, Vec<u8>)> {
    listing
        .lines()
        .filter_map(|l| {
            let (ofs, rest) = l.trim_start().split_once(":  ")?;
            let ofs = usize::from_str_radix(ofs, 16).ok()?;
            let hex = rest.split_whitespace().next()?;
            let mut bytes: Vec<u8> = (0..hex.len() / 2)
                .map(|k| u8::from_str_radix(&hex[2 * k..2 * k + 2], 16).unwrap())
                .collect();
            if arch != "x86_64" || rest.contains(".quad") {
                bytes.reverse();
            }
            Some((ofs, bytes))
        })
        .collect()
}

#[test]
fn the_body_is_the_code_between_prologue_and_epilogue() {
    let (mut bodies, mut diverging) = (0, 0);
    for (ty, arch) in [("riscv", "riscv64"), ("arm", "aarch64"), ("amd", "x86_64")] {
        for (name, mut app) in [
            ("real", compile_real(config_for(ty, false))),
            ("one", compile_one(config_for(ty, false))),
            ("complex", compile_complex(config_for(ty, true))),
        ] {
            for kind in kinds(arch) {
                let Some(code) = kernel(&mut app, kind) else {
                    continue;
                };
                let (bytes, labels) = (code.machine_code().to_vec(), code.labels().to_vec());
                let (start, end) = (label(&labels, "@body"), label(&labels, "@body_end"));
                assert!(start > 0 && start < end, "{name} {arch} {kind}");
                let ctx = format!("{name} {arch} {kind}");
                let opts = DisassemblerOptions::new().body(true).data(false);
                let hex = match disasm::listing(arch, kind, &bytes, &labels, &opts) {
                    Ok(hex) => hex,
                    // a SIMD kernel with a branch leaves its body for the epilogue when the lanes
                    // diverge (non-zero return: the scalar kernel recomputes the rows)
                    Err(e) if *kind == "simd" && e.to_string().contains("@epilogue") => {
                        diverging += 1;
                        continue;
                    }
                    Err(e) => panic!("{ctx}: {e}"),
                };
                bodies += 1;
                let rows = hex_rows(&hex, arch);
                assert_eq!(rows.first().unwrap().0, start, "{ctx}");
                let joined: Vec<u8> = rows.iter().flat_map(|(_, b)| b.clone()).collect();
                assert_eq!(&joined[..], &bytes[start..end], "{ctx}");

                let body = disasm::listing(arch, kind, &bytes, &labels, &opts.asm(true)).unwrap();
                assert!(
                    !body.contains(".globl") && !body.contains(".size"),
                    "{ctx}:\n{body}"
                );
                assert!(
                    !code_lines(&body).iter().any(|l| l.trim() == "ret"),
                    "{ctx}:\n{body}"
                );
            }
        }
    }
    // the branching model's SIMD kernels (real: if-else) leave their body
    eprintln!("{bodies} bodies, {diverging} leaving them");
    // (16 and 2 on x86-64 with AVX; without, no x86 SIMD kernels: 14 and 1)
    assert!(
        bodies >= 14 && diverging >= 1,
        "{bodies} bodies, {diverging} diverging"
    );
}

#[test]
fn a_body_must_not_leave_itself() {
    // nop; jmp 0 (outside the body 1..6); ret
    let code = [0x90, 0xe9, 0xfa, 0xff, 0xff, 0xff, 0xc3, 0, 0];
    let labels = vec![
        (1, "@body".to_string()),
        (6, "@body_end".to_string()),
        (7, "@data".to_string()),
    ];
    let body = DisassemblerOptions::new().asm(true).body(true);
    let e = disasm::listing("x86_64", "scalar", &code, &labels, &body).unwrap_err();
    assert!(e.to_string().contains("outside it"), "{e}");
    // jmp to the body's end (where it finishes): its label ends the body
    let code = [0x90, 0xe9, 0, 0, 0, 0, 0xc3, 0, 0];
    let text = disasm::listing("x86_64", "scalar", &code, &labels, &body).unwrap();
    assert!(text.contains("jmp .L_body_end\n.L_body_end:\n"), "{text}");
    // without the labels there is no body
    let e = disasm::listing("x86_64", "scalar", &code, &labels[2..], &body).unwrap_err();
    assert!(e.to_string().contains("no @body label"), "{e}");
}

/// the x86 kernel to list: the SIMD kernel where the host can compile it (x86-64 with AVX), else the
/// scalar one
fn x86_kernel(app: &mut Application) -> &'static str {
    if kernel(app, "simd").is_some() {
        "simd"
    } else {
        "scalar"
    }
}

#[test]
fn label_prefixes_comments_and_exact() {
    let mut app = compile_real(config_for("amd", false));
    // x86 SIMD kernels need an x86 host with AVX; elsewhere the scalar kernel
    let k = x86_kernel(&mut app);
    let opts = asm().code_prefix(".Lk3_").data_prefix(".Lkd0_");
    let text = app.disassemble(k, &opts).unwrap();
    assert!(text.contains("\n.Lk3_main:\n"), "{text}");
    assert!(text.contains("\n.Lkd0_const_0_:\n"), "{text}");
    assert!(text.contains("[rip+.Lkd0_const_0_]"), "{text}");
    assert!(!text.contains(".L_"), "{text}");

    let plain = app
        .disassemble(k, &opts.clone().exact(false).comments(false))
        .unwrap();
    assert!(text.contains('{') && !plain.contains('{'), "{plain}");
    assert!(!plain.contains(".insn") && !plain.contains('#'), "{plain}");

    // the data area alone, under its prefix
    let data = app.disassemble(k, &opts.clone().code(false)).unwrap();
    assert!(
        data.lines()
            .skip(1)
            .all(|l| l.ends_with(':') || l.starts_with("\t.quad")),
        "{data}"
    );
    assert!(data.contains(".Lkd0_data:\n"), "{data}");
}

#[test]
fn options_from_text() {
    let o = DisassemblerOptions::parse("asm;body;data=0;exact=false;code_prefix=.Lk3_").unwrap();
    let want = DisassemblerOptions::new()
        .asm(true)
        .body(true)
        .data(false)
        .exact(false)
        .code_prefix(".Lk3_");
    assert_eq!(o, want);
    assert_eq!(
        DisassemblerOptions::parse("").unwrap(),
        DisassemblerOptions::default()
    );
    for bad in [
        "bogus",
        "asm=2",
        "code_prefix=a b",
        "data_prefix=",
        "code_prefix=3x",
    ] {
        assert!(DisassemblerOptions::parse(bad).is_err(), "{bad}");
    }
    // in dump's `what`, after the kernel
    let mut app = compile_one(config_for("native", false));
    let d = dir("dump-options");
    let path = d.join("body.s");
    assert!(app.dump(path.to_str().unwrap(), "asm-scalar;body;comments=0"));
    let text = std::fs::read_to_string(&path).unwrap();
    assert!(text.starts_with(".L_body:\n"), "{text}");
    assert!(!app.dump(path.to_str().unwrap(), "asm-scalar;bogus"));
}

/// a body and the data area, listed apart with their prefixes, assemble together (x86-64)
#[test]
fn body_and_data_assemble_together() {
    let Some([as_, _, _]) = binutils("x86_64") else {
        eprintln!("no binutils for x86_64");
        return;
    };
    let mut app = compile_complex(config_for("amd", true));
    let k = x86_kernel(&mut app);
    let mut src = String::from("\t.intel_syntax noprefix\n\t.text\nf:\n");
    for s in 0..2 {
        let body = asm()
            .body(true)
            .data(false)
            .exact(false)
            .comments(false)
            .code_prefix(&format!(".Lk{s}_"))
            .data_prefix(".Lkd0_");
        src += &app.disassemble(k, &body).unwrap();
        src += "\tret\n";
    }
    src += "\t.p2align 6\n";
    src += &app
        .disassemble(k, &asm().code(false).data_prefix(".Lkd0_"))
        .unwrap();
    let d = dir("body-data");
    std::fs::write(d.join("k.s"), &src).unwrap();
    run(&as_, &["-o", "k.o", "k.s"], &d);
}

/// x y + 3.5 and (x - y) / (x x + 1.25) of two states: no function calls, no branches (the f32
/// downgrade refuses both)
fn compile_plain(config: Config) -> Application {
    let mut config = config;
    config.set_symbolica(false);
    let (x, y) = (symjit::var("x"), symjit::var("y"));
    let f = &(&x * &y) + &symjit::Expr::from(3.5);
    let g = &(&x - &y) / &(&(&x * &x) + &symjit::Expr::from(1.25));
    symjit::Compiler::with_config(config)
        .compile(&[x, y], &[f, g])
        .unwrap()
}

#[test]
fn f32_kernels() {
    // the f32 twins (`downgrade_f32`): listed with the f64 kernel's labels, the constants as floats;
    // the assembly form assembles back to the downgraded bytes. Every architecture on any host
    // (`downgrade_f32` rewrites the application's machine code, not the host's).
    let mut checked = 0;
    let mut done = Vec::new();
    for (ty, arch) in [("amd", "x86_64"), ("arm", "aarch64"), ("riscv", "riscv64")] {
        for complex in [false, true] {
            let mut app = compile_plain(config_for(ty, complex));
            for (kind, k) in [
                ("scalar-f32", F32Kernel::Scalar),
                ("simd-f32", F32Kernel::Simd),
            ] {
                if arch == "riscv64" && k == F32Kernel::Simd {
                    assert!(app.disassemble(kind, &asm()).is_err());
                    continue;
                }
                let bytes = match app.downgrade_f32(k) {
                    Ok(bytes) => bytes,
                    Err(e) => {
                        // x86 kernels are SSE ones without an AVX host (no f32 rules; no SIMD
                        // kernel); the downgrade has no rule for some complex kernels' instructions
                        // (x86-64: vshufpd)
                        let avx_host = cfg!(target_arch = "x86_64");
                        assert!(
                            complex || (arch == "x86_64" && (k == F32Kernel::Simd || !avx_host)),
                            "{ty} {kind} {complex}: {e}"
                        );
                        continue;
                    }
                };
                let listing = app.disassemble(kind, &asm()).unwrap();
                let entry = kind.replace('-', "_");
                let ctx = format!("{arch} {kind} complex={complex}:\n{listing}");
                assert!(
                    listing.contains(&format!("symjit {kind} kernel, {arch},")),
                    "{ctx}"
                );
                assert!(listing.contains(&format!("\nsymjit_{entry}:\n")), "{ctx}");
                check_decoded(&listing, &ctx);
                // a constant's note is its float (3.5 = 0x40600000 in both halves)
                assert!(listing.contains(".quad 0x4060000040600000"), "{ctx}");
                assert!(!listing.contains("= 2.0000004731118679"), "{ctx}");
                let d = dir(&format!("f32-{arch}-{kind}-{complex}"));
                assembles_to(&listing, arch, &entry, &bytes, &d);
                // the hex form covers the whole kernel
                let hex = app.disassemble(kind, &DisassemblerOptions::new()).unwrap();
                assert!(hex.contains(&format!("{} bytes", bytes.len())), "{hex}");
                // and a load of a constant notes its float, not the 8 bytes read as a double
                // (0x4060000040600000 = 128.00000190734863); RISC-V's auipc + flw pairs have no
                // note
                if arch != "riscv64" {
                    assert!(hex.contains("> = 3.5"), "{hex}");
                }
                assert!(!hex.contains("= 128.0000019"), "{hex}");
                checked += 1;
                done.push(format!(
                    "{arch} {kind}{}",
                    if complex { " complex" } else { "" }
                ));
            }
        }
    }
    // at least the real kernels: AArch64 scalar and SIMD, RISC-V scalar (and x86-64 scalar on an x86 host)
    assert!(checked >= 3, "{checked}");
    eprintln!("f32 listings checked: {}", done.join(", "));
}
