//! Disassembly of symjit's machine code (cargo feature `disasm`; `Application::disassemble`,
//! `dump(.., "asm-simd")`, symjit-utils' `sjb2asm`): a kernel as assembly text that GNU `as`
//! assembles back to the same bytes (`Mode::Asm`), or an objdump-like listing with the offset and
//! the bytes of each instruction (`Mode::Hex`). Written on the `asm` branch (96fbdb3), kept in
//! symjit-utils (2.29.x), here since 2.30.0. Nothing outside this module depends on it.
//!
//! The decoders read the finished bytes (`MachineCode::dumps`) and know only the instructions
//! symjit's encoders emit, spelled so that the assembler encodes them as symjit did (e.g. RISC-V
//! `add rd, rs, zero`, not `mv`, which assembles to `addi`); anything else is written as raw data
//! of the same bytes (`.word`, `.inst`). The labels are the assembler's (`MachineCode::labels`,
//! symjit 2.29.2): they name branch targets and label references, and the label `@data` is where
//! the data area starts: the constants (`_const_N_`), the function table (`_func_op_`,
//! `_simd_op_`, `_env_op_`) and the generators' own constants, written as `.quad`s. Bytes without
//! labels (a `dump(.., "scalar")` file) get their `@data` from `data_start`, the lowest address
//! the code references.
//!
//! The assembly form: the labels become local symbols (`@self` is `.L_self`, `_const_0_` is
//! `.L_const_0_`; targets without a label get `.L_at_<offset>`), branches and label references
//! use them, and the entry is the global function `symjit_<kind>` (`symjit_scalar`, ...). The
//! function table holds addresses in the process that compiled the kernel.
//!
//! Decoders: RISC-V (`riscv.rs`), AArch64 (`arm.rs`), x86-64 (`x86.rs`). Their tests
//! (`*_tests.rs`) are generated from symjit's encoder tests by `gen_tests.py`.

use anyhow::{anyhow, Result};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt::Write;

pub mod arm;
pub mod riscv;
pub mod verify;
pub mod x86;

#[cfg(test)]
mod arm_tests;
#[cfg(test)]
mod riscv_tests;
#[cfg(test)]
mod x86_tests;

/// what the listing is for
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Mode {
    /// assembler input: no offsets or bytes, symbolic labels and references
    Asm,
    /// for reading: the offset and the bytes of each line, numeric targets
    Hex,
}

/// What `listing` writes (`Application::disassemble`; `dump(.., "asm-simd;body;...")`). The default
/// is the whole kernel as a listing with offsets and bytes. Set the fields through the builder
/// methods (`DisassemblerOptions::new().asm(true).body(true)`) or `parse`: options may be added.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct DisassemblerOptions {
    /// assembler input (GNU `as`; Intel syntax on x86-64) instead of a listing with offsets and bytes
    pub asm: bool,
    /// only the body, the code between the labels `@body` and `@body_end` (the replayed MIR): no
    /// prologue, epilogue or function directives. A body that refers to code outside it (other than
    /// its end, which ends it) is an error: e.g. a SIMD kernel with branches whose lanes may diverge
    /// (`simd_branch` off) jumps from its body to `@epilogue` to return non-zero.
    pub body: bool,
    /// the code (false: only the data area)
    pub code: bool,
    /// the data area after the code: the constants and the function table
    pub data: bool,
    /// what makes `as` encode each instruction exactly as symjit did (`{load}`, `{disp8}`, `.insn`);
    /// false: the plain instructions, for code whose operands are rewritten
    pub exact: bool,
    /// the header line and the comments (label references, the values of constants)
    pub comments: bool,
    /// the prefix of the code labels in the assembly form (default `.L_`: `.L_main`)
    pub code_prefix: Option<String>,
    /// the prefix of the data labels in the assembly form (default `.L_`: `.L_const_0_`)
    pub data_prefix: Option<String>,
}

impl Default for DisassemblerOptions {
    fn default() -> Self {
        DisassemblerOptions {
            asm: false,
            body: false,
            code: true,
            data: true,
            exact: true,
            comments: true,
            code_prefix: None,
            data_prefix: None,
        }
    }
}

impl DisassemblerOptions {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn asm(mut self, on: bool) -> Self {
        self.asm = on;
        self
    }

    pub fn body(mut self, on: bool) -> Self {
        self.body = on;
        self
    }

    pub fn code(mut self, on: bool) -> Self {
        self.code = on;
        self
    }

    pub fn data(mut self, on: bool) -> Self {
        self.data = on;
        self
    }

    pub fn exact(mut self, on: bool) -> Self {
        self.exact = on;
        self
    }

    pub fn comments(mut self, on: bool) -> Self {
        self.comments = on;
        self
    }

    pub fn code_prefix(mut self, prefix: &str) -> Self {
        self.code_prefix = Some(prefix.to_string());
        self
    }

    pub fn data_prefix(mut self, prefix: &str) -> Self {
        self.data_prefix = Some(prefix.to_string());
        self
    }

    /// The options in `spec`, `;`-separated `key` (true) or `key=value` items on the defaults:
    /// `asm`, `body`, `code`, `data`, `exact`, `comments` (`1`/`0`, `true`/`false`),
    /// `code_prefix=.Lk3_`, `data_prefix=.Lkd0_`; e.g. `"asm;body;data=0;exact=0"`.
    pub fn parse(spec: &str) -> Result<Self> {
        let mut opts = Self::default();
        for item in spec.split(';').map(str::trim).filter(|s| !s.is_empty()) {
            let (key, value) = item.split_once('=').unwrap_or((item, "1"));
            let flag = || match value {
                "1" | "true" => Ok(true),
                "0" | "false" => Ok(false),
                _ => Err(anyhow!("{key}={value}: 1, 0, true or false")),
            };
            match key {
                "asm" => opts.asm = flag()?,
                "body" => opts.body = flag()?,
                "code" => opts.code = flag()?,
                "data" => opts.data = flag()?,
                "exact" => opts.exact = flag()?,
                "comments" => opts.comments = flag()?,
                "code_prefix" => opts.code_prefix = Some(prefix(value)?),
                "data_prefix" => opts.data_prefix = Some(prefix(value)?),
                _ => return Err(anyhow!("unknown disassembler option `{key}`")),
            }
        }
        Ok(opts)
    }
}

/// a label prefix: the characters of an assembler symbol
fn prefix(value: &str) -> Result<String> {
    let ok = !value.is_empty()
        && !value.starts_with(|c: char| c.is_ascii_digit())
        && value
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '.' || c == '$');
    if ok {
        Ok(value.to_string())
    } else {
        Err(anyhow!(
            "label prefix `{value}`: letters, digits, `_`, `.`, `$`"
        ))
    }
}

/// a piece of an instruction's text
#[derive(Clone, Debug, PartialEq)]
pub enum Piece {
    Text(String),
    /// an address in the kernel (a branch target, a literal): its label, or the address
    Target(usize),
    /// the page an `adrp` computes (`page`), for the label of its pair (`target`)
    Page {
        page: usize,
        target: Option<usize>,
    },
    /// the low 12 bits of `target` (`:lo12:` of its label), `value` as encoded
    Lo12 {
        target: usize,
        value: i64,
    },
    /// a pc-relative reference to `target` (x86 `[rip+label]`): `+label`, or the displacement
    /// `value` (`+0x10`)
    Rel {
        target: usize,
        value: i64,
    },
}

/// one instruction (or data item) of the listing
#[derive(Clone, Debug)]
pub struct Item {
    pub pc: usize,
    /// the bytes as the hex listing shows them
    pub hex: String,
    pub pieces: Vec<Piece>,
    /// the same bytes as data, when a piece cannot be written symbolically
    pub raw: String,
    /// the address it references (shown as a comment, with the constant's value)
    pub refers: Option<usize>,
    /// a comment of its own (e.g. the value a `lui` + `addi` pair loads)
    pub note: Option<String>,
}

impl Item {
    pub fn text(pc: usize, hex: String, text: String, raw: String) -> Item {
        Item {
            pc,
            hex,
            pieces: vec![Piece::Text(text)],
            raw,
            refers: None,
            note: None,
        }
    }
}

/// a decoder of one architecture
pub trait Decoder {
    /// decodes `code` (the code area of a kernel, from offset 0) into items
    fn decode(&self, code: &[u8]) -> Vec<Item>;
    /// the comment marker of its assembler
    fn comment(&self) -> &'static str;
    /// the directives the assembly form starts with (after `.text`)
    fn directives(&self) -> Vec<&'static str>;
}

/// the architectures with a decoder, as `listing` names them
pub const ARCHS: &[&str] = &["x86_64", "aarch64", "riscv64"];

/// the decoder of `arch` ("x86_64", "aarch64", "riscv64")
pub fn decoder(arch: &str) -> Result<Box<dyn Decoder>> {
    match arch {
        "riscv64" => Ok(Box::new(riscv::RiscvDecoder)),
        "aarch64" => Ok(Box::new(arm::ArmDecoder)),
        "x86_64" => Ok(Box::new(x86::X86Decoder)),
        _ => Err(anyhow!("no disassembler for {} yet", arch)),
    }
}

/// Where the data area of a kernel without labels starts: the lowest address after an instruction
/// that the instruction references, jumps and calls excepted (they reference code: RISC-V calls
/// the compress-mode bodies with `auipc` + `jalr`); the end if the code references no data. Checked
/// against `@data` on 70 kernels of the three architectures (`plans/sjb2asm`). A constant that no
/// instruction loads, at the start of the data area, would be decoded as code; symjit emits none,
/// except the zeros that align the constants of an AArch64 SIMD kernel to 16 bytes (symjit 2.29.5,
/// constants through a base register): on AArch64 and RISC-V, where a zero word is not an
/// instruction symjit emits (`udf #0`, illegal), the zero words before the first constant are data.
pub fn data_start(arch: &str, code: &[u8]) -> Result<usize> {
    const JUMPS: &[&str] = &["jal", "jalr", "j", "b", "bl", "jmp", "call"];
    let items = decoder(arch)?.decode(code);
    let jump =
        |i: &Item| matches!(i.pieces.first(), Some(Piece::Text(t)) if JUMPS.contains(&t.as_str()));
    let mut start = items
        .iter()
        .filter(|i| !jump(i))
        .filter_map(|i| i.refers.filter(|r| *r > i.pc && *r < code.len()))
        .min()
        .unwrap_or(code.len());
    if matches!(arch, "aarch64" | "riscv64") {
        while start >= 4 && start % 4 == 0 && code[start - 4..start] == [0; 4] {
            start -= 4;
        }
    }
    Ok(start)
}

/// whether a data label holds an address (the function table) rather than a double
fn is_address(name: &str) -> bool {
    name.starts_with("_func_") || name.starts_with("_simd_") || name.starts_with("_env_")
}

/// the constant at `ofs`, as text: the 8 bytes as a double, or (`f32`: an f32 kernel's data area,
/// the float in both halves) the low 4 as a float
fn constant_at(code: &[u8], ofs: usize, f32: bool) -> Option<String> {
    let b = code.get(ofs..ofs + 8)?;
    let q = u64::from_le_bytes(b.try_into().ok()?);
    Some(if f32 {
        format!("{:?}", f32::from_bits(q as u32))
    } else {
        format!("{:?}", f64::from_bits(q))
    })
}

/// a label as an assembler symbol: local (`.L`), with only the characters `as` accepts; with
/// `prefix`, the prefix and the name without its own (`@main`, `_const_0_`: `main`, `const_0_`)
fn asm_name(name: &str, prefix: Option<&str>) -> String {
    let clean: String = name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '.' || c == '$' {
                c
            } else {
                '_'
            }
        })
        .collect();

    if let Some(prefix) = prefix {
        let base = clean
            .strip_prefix(".L_")
            .or_else(|| clean.strip_prefix(".L"))
            .or_else(|| clean.strip_prefix('_'))
            .unwrap_or(&clean);
        format!("{}{}", prefix, base)
    } else if clean.starts_with(".L") {
        clean
    } else if clean.starts_with('_') {
        format!(".L{}", clean)
    } else {
        format!(".L_{}", clean)
    }
}

/// drops what makes `as` encode an instruction exactly as symjit did: the leading pseudo-prefixes
/// (`{load}`, `{disp8}`, `{disp32}`, ...)
fn plain(text: &str) -> &str {
    let mut t = text;
    while t.starts_with('{') {
        match t.find("} ") {
            Some(k) => t = &t[k + 2..],
            None => break,
        }
    }
    t
}

/// the data area as items: `.quad`s, split where a label falls inside one
/// (`f32`: an f32 kernel's data area, each double converted to its float in both halves: the notes
/// show the float)
fn data_items(code: &[u8], code_end: usize, labels: &BTreeMap<usize, Vec<&str>>, f32: bool) -> Vec<Item> {
    let mut items = Vec::new();
    let mut ofs = code_end;
    let mut kind_address = false;

    while ofs < code.len() {
        if let Some(name) = labels.get(&ofs).and_then(|names| names.last()) {
            kind_address = is_address(name);
        }

        // the next label after `ofs` limits this item
        let next = labels
            .range(ofs + 1..)
            .next()
            .map(|(o, _)| *o)
            .unwrap_or(code.len())
            .min(code.len());

        if next - ofs >= 8 {
            let q = u64::from_le_bytes(code[ofs..ofs + 8].try_into().unwrap());
            let note = if kind_address {
                "address in the process that compiled the kernel".to_string()
            } else if f32 {
                format!("{:?}", f32::from_bits(q as u32))
            } else {
                format!("{:?}", f64::from_bits(q))
            };
            let text = format!(".quad 0x{:016x}", q);
            let mut item = Item::text(ofs, format!("{:016x}", q), text.clone(), text);
            item.note = Some(note);
            items.push(item);
            ofs += 8;
        } else {
            let b = &code[ofs..next];
            let hex: Vec<String> = b.iter().map(|x| format!("{:02x}", x)).collect();
            let bytes: Vec<String> = b.iter().map(|x| format!("0x{:02x}", x)).collect();
            let text = format!(".byte {}", bytes.join(", "));
            items.push(Item::text(ofs, hex.join(""), text.clone(), text));
            ofs = next;
        }
    }

    items
}

/// the listing of a kernel (`kind`: "scalar", "simd" or "fast", or the f32 twins "scalar-f32" and
/// "simd-f32", whose constants are floats) as `opts` asks
pub fn listing(
    arch: &str,
    kind: &str,
    code: &[u8],
    labels: &[(usize, String)],
    opts: &DisassemblerOptions,
) -> Result<String> {
    let dec = decoder(arch)?;
    let cc = dec.comment();
    let mode = if opts.asm { Mode::Asm } else { Mode::Hex };

    let mut by_offset: BTreeMap<usize, Vec<&str>> = BTreeMap::new();
    for (ofs, name) in labels {
        by_offset.entry(*ofs).or_default().push(name.as_str());
    }

    let code_end = by_offset
        .iter()
        .find(|(_, names)| names.contains(&"@data"))
        .map(|(ofs, _)| *ofs)
        .unwrap_or(code.len())
        .min(code.len());

    // the code written: the body (`@body` .. `@body_end`) or all of it
    let label_at = |name: &str| {
        labels
            .iter()
            .find(|(_, n)| n == name)
            .map(|(o, _)| *o)
            .ok_or_else(|| anyhow!("the kernel has no {name} label: no body to list"))
    };
    let (start, end) = if opts.body {
        (label_at("@body")?, label_at("@body_end")?)
    } else {
        (0, code_end)
    };

    let f32 = kind.ends_with("-f32");
    let mut items = dec.decode(&code[..code_end]);
    items.extend(data_items(code, code_end, &by_offset, f32));

    // the points a label can be written at: item starts and the end
    let mut points: HashSet<usize> = items.iter().map(|i| i.pc).collect();
    points.insert(code.len());

    // the names of the labels (unique assembler symbols in the assembly form), and one for every
    // other target; of several labels at one offset, references name the last (`_const_0_`
    // rather than `@data`)
    let prefix_of = |ofs: usize| {
        if ofs >= code_end {
            opts.data_prefix.as_deref()
        } else {
            opts.code_prefix.as_deref()
        }
    };
    let mut names: HashMap<usize, String> = HashMap::new();
    let mut lines_of: BTreeMap<usize, Vec<String>> = BTreeMap::new();
    let mut taken: HashSet<String> = HashSet::new();
    let unique = |base: String, taken: &mut HashSet<String>| {
        let mut name = base.clone();
        let mut n = 1;
        while taken.contains(&name) {
            name = format!("{}_{}", base, n);
            n += 1;
        }
        taken.insert(name.clone());
        name
    };

    for (ofs, labs) in &by_offset {
        for lab in labs {
            let shown = match mode {
                Mode::Asm => unique(asm_name(lab, prefix_of(*ofs)), &mut taken),
                Mode::Hex => lab.to_string(),
            };
            lines_of.entry(*ofs).or_default().push(shown.clone());
            names.insert(*ofs, shown);
        }
    }

    let targets_of = |i: &Item| -> Vec<usize> {
        i.pieces
            .iter()
            .filter_map(|p| match p {
                Piece::Target(t) => Some(*t),
                Piece::Page {
                    target: Some(t), ..
                }
                | Piece::Lo12 { target: t, .. }
                | Piece::Rel { target: t, .. } => Some(*t),
                _ => None,
            })
            .collect()
    };
    let targets: Vec<usize> = items.iter().flat_map(targets_of).collect();
    for t in targets {
        if mode == Mode::Asm && points.contains(&t) && !names.contains_key(&t) {
            let base = match prefix_of(t) {
                Some(p) => format!("{}at_{:x}", p, t),
                None => format!(".L_at_{:x}", t),
            };
            let name = unique(base, &mut taken);
            lines_of.entry(t).or_default().push(name.clone());
            names.insert(t, name);
        }
    }

    // the items written
    let in_code = |i: &Item| i.pc < code_end && i.pc >= start && i.pc < end;
    let shown: Vec<&Item> = items
        .iter()
        .filter(|i| {
            if i.pc < code_end {
                opts.code && in_code(i)
            } else {
                opts.data
            }
        })
        .collect();

    // a body is complete: it refers to no code outside it but its end
    if opts.body && opts.code {
        for i in shown.iter().filter(|i| i.pc < code_end) {
            for t in targets_of(i) {
                if t < code_end && !(start <= t && t <= end) {
                    let name = names.get(&t).cloned().unwrap_or_default();
                    return Err(anyhow!(
                        "the body (0x{:x}..0x{:x}) refers to 0x{:x} {}, outside it (at 0x{:x})",
                        start,
                        end,
                        t,
                        name,
                        i.pc
                    ));
                }
            }
        }
    }

    // a piece as text; None if the assembly form cannot write it
    let render = |p: &Piece| -> Option<String> {
        match (mode, p) {
            (_, Piece::Text(s)) => Some(s.clone()),
            (Mode::Asm, Piece::Target(t)) if points.contains(t) => names.get(t).cloned(),
            (
                Mode::Asm,
                Piece::Page {
                    target: Some(t), ..
                },
            ) if points.contains(t) => names.get(t).cloned(),
            (Mode::Asm, Piece::Lo12 { target, .. }) if points.contains(target) => {
                names.get(target).map(|n| format!(":lo12:{}", n))
            }
            (Mode::Asm, Piece::Rel { target, .. }) if points.contains(target) => {
                names.get(target).map(|n| format!("+{}", n))
            }
            (Mode::Asm, _) => None,
            (Mode::Hex, Piece::Target(t)) => Some(match names.get(t) {
                Some(n) => format!("0x{:x} <{}>", t, n),
                None => format!("0x{:x}", t),
            }),
            (Mode::Hex, Piece::Page { page, .. }) => Some(format!("0x{:x}", page)),
            (Mode::Hex, Piece::Lo12 { value, .. }) => Some(value.to_string()),
            (Mode::Hex, Piece::Rel { value, .. }) => Some(x86::signed_hex(*value)),
        }
    };

    let mut out = String::new();
    let entry = format!("symjit_{}", kind.replace('-', "_"));
    // the function's directives: the whole code in the assembly form
    let function = mode == Mode::Asm && opts.code && !opts.body;

    if opts.comments {
        let _ = writeln!(
            out,
            "{} symjit {} kernel, {}, {} bytes: code 0x0..0x{:x}, data 0x{:x}..0x{:x}{}",
            cc,
            kind,
            arch,
            code.len(),
            code_end,
            code_end,
            code.len(),
            if opts.body {
                format!("; body 0x{:x}..0x{:x}", start, end)
            } else {
                String::new()
            }
        );
    }

    if function {
        let _ = writeln!(out, "\t.text");
        for d in dec.directives() {
            let _ = writeln!(out, "\t{}", d);
        }
        let _ = writeln!(out, "\t.globl {}", entry);
        let _ = writeln!(out, "\t.type {}, %function", entry);
        let _ = writeln!(out, "{}:", entry);
    }

    let mut ended = false;
    for item in &shown {
        if item.pc >= code_end && !ended {
            ended = true;
            if opts.body {
                // the labels of the body's end, where it jumps to finish
                for name in lines_of.get(&end).map(|v| &v[..]).unwrap_or(&[]) {
                    let _ = writeln!(out, "{}:", name);
                }
            }
            if function {
                let _ = writeln!(out, "\t.size {}, .-{}", entry, entry);
            }
        }

        for name in lines_of.get(&item.pc).map(|v| &v[..]).unwrap_or(&[]) {
            let _ = writeln!(out, "{}:", name);
        }

        let text = item
            .pieces
            .iter()
            .map(render)
            .collect::<Option<Vec<String>>>()
            .map(|v| v.concat())
            .unwrap_or_else(|| item.raw.clone());

        // for reading, or without `exact`, an `.insn` line shows the instruction its comment names
        let readable =
            (mode == Mode::Hex || !opts.exact) && text.starts_with(".insn") && item.note.is_some();
        let text = if readable {
            item.note.clone().unwrap()
        } else if opts.exact {
            text
        } else {
            plain(&text).to_string()
        };

        let mut comment = Vec::new();
        if let Some(t) = item.refers {
            let name = names.get(&t).cloned();
            let mut c = match (mode, name) {
                (Mode::Asm, Some(n)) => n,
                (Mode::Hex, Some(n)) => format!("0x{:x} <{}>", t, n),
                (_, None) => format!("0x{:x}", t),
            };
            let label = by_offset.get(&t).and_then(|v| v.last());
            if t >= code_end && label.map(|l| !is_address(l)).unwrap_or(false)
                && let Some(x) = constant_at(code, t, f32) {
                    let _ = write!(c, " = {}", x);
                }
            comment.push(c);
        }
        if let Some(note) = item.note.as_ref().filter(|_| !readable) {
            comment.push(note.clone());
        }

        let mut line = match mode {
            Mode::Asm => format!("\t{}", text),
            Mode::Hex => format!("{:>8x}:  {:<16}  {}", item.pc, item.hex, text),
        };
        if opts.comments && !comment.is_empty() {
            let _ = write!(line, "    {} {}", cc, comment.join("; "));
        }
        let _ = writeln!(out, "{}", line);
    }

    if !ended {
        if opts.body && opts.code {
            for name in lines_of.get(&end).map(|v| &v[..]).unwrap_or(&[]) {
                let _ = writeln!(out, "{}:", name);
            }
        }
        if function {
            let _ = writeln!(out, "\t.size {}, .-{}", entry, entry);
        }
    }
    if opts.data || code_end == code.len() && opts.code && !opts.body {
        for name in lines_of.get(&code.len()).map(|v| &v[..]).unwrap_or(&[]) {
            let _ = writeln!(out, "{}:", name);
        }
    }

    Ok(out)
}
