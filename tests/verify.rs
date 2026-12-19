//! The register verifier (`Application::verify`, cargo feature `disasm`; `rust/disasm/verify.rs`):
//! kernels as symjit compiles them verify without errors on the three architectures (compiled on
//! any host, never run), and kernels altered by hand to read a register nothing wrote, or to skip
//! an output's store, are caught.
#![cfg(feature = "disasm")]

use symjit::{Application, Complex, Composer, Config, DisassemblerOptions, Slot, Translator};

/// symjit's defaults for the target `ty` (as `tests/disasm.rs`)
fn config_for(ty: &str, complex: bool) -> Config {
    let mut config = Config::from_name(ty, 0).unwrap();
    config.set_simd(true);
    config.set_cse(true);
    config.set_fastmath(false);
    config.set_opt_level(2);
    config.set_complex(complex);
    config
}

/// out0 = p0 p1 + p2;  out1 = exp(p0) p1;  out2 = p0 ? p0 p2 : p1 + 7.5
fn compile(config: Config) -> Application {
    let mut t = Translator::new(config);
    t.set_num_params(3);
    let (p0, p1, p2) = (Slot::Param(0), Slot::Param(1), Slot::Param(2));
    let c75 = t.append_constant(Complex::new(7.5, 0.0)).unwrap();

    t.append_mul(&Slot::Temp(0), &[p0, p1], 0).unwrap();
    t.append_add(&Slot::Out(0), &[Slot::Temp(0), p2], 0)
        .unwrap();

    t.append_fun(&Slot::Temp(1), "exp", &[p0], false).unwrap();
    t.append_mul(&Slot::Out(1), &[Slot::Temp(1), p1], 0)
        .unwrap();

    t.append_if_else(&p0, 0).unwrap();
    t.append_mul(&Slot::Temp(3), &[p0, p2], 0).unwrap();
    t.append_goto(1).unwrap();
    t.append_label(0).unwrap();
    t.append_add(&Slot::Temp(4), &[p1, Slot::Const(c75)], 0)
        .unwrap();
    t.append_label(1).unwrap();
    t.append_join(&Slot::Out(2), &p0, &Slot::Temp(3), &Slot::Temp(4))
        .unwrap();

    t.compile().unwrap()
}

const TARGETS: &[&str] = &["riscv", "arm", "amd"];

/// the body of a kernel's listing: (offset, bytes, text)
fn body(app: &mut Application, kernel: &str) -> Vec<(usize, Vec<u8>, String)> {
    let text = app
        .disassemble(kernel, &DisassemblerOptions::new().body(true))
        .unwrap();
    let mut out = Vec::new();
    for line in text.lines() {
        let Some((ofs, rest)) = line.trim().split_once(':') else {
            continue;
        };
        let Ok(ofs) = usize::from_str_radix(ofs, 16) else {
            continue;
        };
        let rest = rest.trim();
        let (hex, text) = rest.split_once(char::is_whitespace).unwrap_or((rest, ""));
        let bytes: Vec<u8> = (0..hex.len())
            .step_by(2)
            .map(|k| u8::from_str_radix(&hex[k..k + 2], 16).unwrap())
            .collect();
        let text = text.trim();
        let text = text
            .split('#')
            .next()
            .unwrap()
            .split("//")
            .next()
            .unwrap()
            .trim();
        // without the pseudo-prefixes (`{disp8}`, `{load}`) and the `rex.w` of SSE code
        let mut text = text;
        while text.starts_with('{')
            && let Some(k) = text.find("} ")
        {
            text = &text[k + 2..];
        }
        let text = text.strip_prefix("rex.w ").unwrap_or(text);
        out.push((ofs, bytes, text.to_string()));
    }
    out
}

/// the kernel's bytes
fn code_of(app: &Application, kernel: &str) -> Vec<u8> {
    let m = match kernel {
        "scalar" => app.compiled.as_ref(),
        "simd" => app.compiled_simd.as_ref(),
        _ => app.compiled_fast.as_ref(),
    };
    m.unwrap().machine_code().to_vec()
}

/// the instruction word (ARM, RISC-V) at the start of `b`
fn word(b: &[u8]) -> u32 {
    u32::from_le_bytes(b[..4].try_into().unwrap())
}

#[test]
fn compiled_kernels_verify() {
    for ty in TARGETS {
        for complex in [false, true] {
            let mut app = compile(config_for(ty, complex));
            for kernel in ["scalar", "simd"] {
                if kernel == "simd" {
                    app.prepare_simd();
                    if app.compiled_simd.is_none() {
                        continue;
                    }
                }
                let report = app.verify(kernel).unwrap();
                assert!(
                    !report.has_errors(),
                    "{ty}, complex = {complex}, {kernel}:\n{report}"
                );
                assert!(report.instructions > 10, "{report}");
            }
        }
    }
}

/// The first arithmetic instruction of the scalar body is changed to read a register that
/// nothing writes: the verifier names it.
#[test]
fn an_unwritten_source_register_is_an_error() {
    for ty in TARGETS {
        let mut app = compile(config_for(ty, false));
        let lines = body(&mut app, "scalar");
        let mut code = code_of(&app, "scalar");
        let (expected, done) = match *ty {
            "amd" => {
                // VEX: vvvv (the first source) = xmm15
                let Some((ofs, bytes, _)) = lines.iter().find(|(_, b, t)| {
                    b[0] == 0xc5 && (t.starts_with("vmulsd") || t.starts_with("vaddsd"))
                }) else {
                    // a CPU without AVX: SSE code (obsolete)
                    continue;
                };
                code[ofs + 1] = bytes[1] & 0x87;
                ("reads xmm15", true)
            }
            "arm" => {
                // Rm = v28
                let (ofs, bytes, _) = lines
                    .iter()
                    .find(|(_, _, t)| t.starts_with("fmul d") || t.starts_with("fadd d"))
                    .unwrap();
                let _ = bytes;
                let w = (word(&code[*ofs..]) & !(0x1f << 16)) | (28 << 16);
                code[*ofs..ofs + 4].copy_from_slice(&w.to_le_bytes());
                ("reads v28", true)
            }
            _ => {
                // rs2 = ft10
                let (ofs, bytes, _) = lines
                    .iter()
                    .find(|(_, _, t)| t.starts_with("fmul.d") || t.starts_with("fadd.d"))
                    .unwrap();
                let _ = bytes;
                let w = (word(&code[*ofs..]) & !(0x1f << 20)) | (30 << 20);
                code[*ofs..ofs + 4].copy_from_slice(&w.to_le_bytes());
                ("reads ft10", true)
            }
        };
        assert!(done);
        let report = app.verify_code("scalar", Some(&code)).unwrap();
        assert!(
            report.errors().any(|f| f.message.starts_with(expected)),
            "{ty}: expected `{expected}`:\n{report}"
        );
    }
}

/// The store of an output is replaced by no-ops: the output is not written.
#[test]
fn an_output_not_written_is_an_error() {
    for ty in TARGETS {
        let mut app = compile(config_for(ty, false));
        let lines = body(&mut app, "scalar");
        let mut code = code_of(&app, "scalar");
        let store = lines
            .iter()
            .rev()
            .find(|(_, _, t)| match *ty {
                "amd" => {
                    (t.starts_with("vmovsd qword") || t.starts_with("movsd qword"))
                        && t.contains("ptr [r13")
                }
                "arm" => t.starts_with("str d") && t.contains("[x19"),
                _ => t.starts_with("fsd") && t.contains("(s1)"),
            })
            .unwrap_or_else(|| panic!("{ty}: no output store in\n{lines:?}"));
        let (ofs, bytes, _) = store;
        match *ty {
            "amd" => code[*ofs..ofs + bytes.len()].fill(0x90),
            "arm" => code[*ofs..ofs + 4].copy_from_slice(&0xd503201fu32.to_le_bytes()),
            _ => code[*ofs..ofs + 4].copy_from_slice(&0x00000013u32.to_le_bytes()),
        }
        let report = app.verify_code("scalar", Some(&code)).unwrap();
        assert!(
            report
                .errors()
                .any(|f| f.message.contains("is not written")),
            "{ty}:\n{report}"
        );
    }
}

/// A value loaded before a call and read after it is clobbered by the call (every FP register
/// a call may change): the verifier reports the read. Made by moving a load of an input from
/// after the call (where the kernel reloads it) to before it.
#[test]
fn a_register_read_across_a_call_is_an_error() {
    let mut app = compile(config_for("riscv", false));
    let lines = body(&mut app, "scalar");
    let mut code = code_of(&app, "scalar");
    // the call, and the first FP load after it that is not of its result
    let call = lines
        .iter()
        .position(|(_, _, t)| t.starts_with("jalr"))
        .unwrap();
    let (ofs, bytes, text) = lines[call + 1..]
        .iter()
        .find(|(_, _, t)| t.starts_with("fld") && t.contains("(s4)"))
        .unwrap()
        .clone();
    // turn it into a no-op and load the same register before the call, over the instruction
    // before the call's `auipc` (the argument's move into fa0 is earlier)
    let reg = text
        .split_whitespace()
        .nth(1)
        .unwrap()
        .trim_end_matches(',')
        .to_string();
    let auipc = lines[..call]
        .iter()
        .rposition(|(_, _, t)| t.starts_with("auipc"))
        .unwrap();
    let (before, _, _) = &lines[auipc - 1];
    let _ = bytes;
    let moved = code[ofs..ofs + 4].to_vec();
    code[ofs..ofs + 4].copy_from_slice(&0x00000013u32.to_le_bytes());
    code[*before..before + 4].copy_from_slice(&moved);
    let report = app.verify_code("scalar", Some(&code)).unwrap();
    assert!(
        report
            .errors()
            .any(|f| f.message.starts_with(&format!("reads {reg},"))),
        "expected a read of {reg}:\n{report}"
    );
}

/// out0 = p0 p1 + exp(p0) p1 + p0 p0, with `promote` (inputs read more than once stay in registers)
/// and `verify` (the trace labels of the clobber check)
fn compile_promoted(ty: &str) -> Application {
    let mut config = config_for(ty, false);
    config.set_fastmath(true);
    config.set_promote(true);
    config.set_verify(true);
    let mut t = Translator::new(config);
    t.set_num_params(2);
    let (p0, p1) = (Slot::Param(0), Slot::Param(1));
    t.append_mul(&Slot::Temp(0), &[p0, p1], 0).unwrap();
    t.append_fun(&Slot::Temp(1), "exp", &[p0], false).unwrap();
    t.append_mul(&Slot::Temp(2), &[Slot::Temp(1), p1], 0)
        .unwrap();
    t.append_mul(&Slot::Temp(3), &[p0, p0], 0).unwrap();
    t.append_add(&Slot::Temp(4), &[Slot::Temp(0), Slot::Temp(2)], 0)
        .unwrap();
    t.append_add(&Slot::Out(0), &[Slot::Temp(4), Slot::Temp(3)], 0)
        .unwrap();
    t.compile().unwrap()
}

/// the FP register number of an operand (`fa2`, `d4`)
fn fp_number(ty: &str, name: &str) -> Option<u32> {
    const RV_F: [&str; 32] = [
        "ft0", "ft1", "ft2", "ft3", "ft4", "ft5", "ft6", "ft7", "fs0", "fs1", "fa0", "fa1", "fa2",
        "fa3", "fa4", "fa5", "fa6", "fa7", "fs2", "fs3", "fs4", "fs5", "fs6", "fs7", "fs8", "fs9",
        "fs10", "fs11", "ft8", "ft9", "ft10", "ft11",
    ];
    if ty == "riscv" {
        RV_F.iter().position(|r| *r == name).map(|k| k as u32)
    } else {
        name.strip_prefix('d')?.parse().ok()
    }
}

/// A generator that writes a register holding a value read later, inside the code of an MIR
/// instruction whose destination it is not (dev's RISC-V `pow2i` and its scratch `ft11`; the
/// `Temp`/`Ret` aliasing bugs). The register is valid before and after, so only the clobber
/// check (the trace labels of `verify`) finds it: the destination of the next-to-last
/// arithmetic instruction is changed to a register the last one reads.
#[test]
fn a_clobbered_live_register_is_an_error() {
    for ty in ["riscv", "arm"] {
        let mut app = compile_promoted(ty);
        let clean = app.verify("scalar").unwrap();
        assert!(!clean.has_errors(), "{ty}:\n{clean}");

        let lines = body(&mut app, "scalar");
        let mut code = code_of(&app, "scalar");
        let arith: Vec<&(usize, Vec<u8>, String)> = lines
            .iter()
            .filter(|(_, _, t)| {
                ["fmul", "fadd", "fmadd", "fsub", "fmsub"]
                    .iter()
                    .any(|m| t.starts_with(m))
            })
            .collect();
        assert!(arith.len() >= 2, "{ty}: {lines:?}");
        let operands = |t: &str| -> Vec<String> {
            let rest = t.split_once(char::is_whitespace).unwrap().1;
            rest.split(',').map(|o| o.trim().to_string()).collect()
        };
        let (ofs, _, text) = arith[arith.len() - 2];
        let last = operands(&arith[arith.len() - 1].2);
        let dst = operands(text)[0].clone();
        let victim = last[1..]
            .iter()
            .find(|r| **r != dst)
            .unwrap_or_else(|| panic!("{ty}: {last:?}"))
            .clone();
        let k = fp_number(ty, &victim).unwrap();
        let w = word(&code[*ofs..]);
        let w = if ty == "riscv" {
            (w & !(0x1f << 7)) | (k << 7)
        } else {
            (w & !0x1f) | k
        };
        code[*ofs..ofs + 4].copy_from_slice(&w.to_le_bytes());

        let report = app.verify_code("scalar", Some(&code)).unwrap();
        let expected = format!(
            "clobbers {}",
            if ty == "riscv" {
                victim.clone()
            } else {
                format!("v{k}")
            }
        );
        assert!(
            report.errors().any(|f| f.message.starts_with(&expected)),
            "{ty}: expected `{expected}` (`{text}` now writes {victim}):\n{report}"
        );
    }
}
