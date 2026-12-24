//! An application as JSON: the "symjit-application" file, which holds what a saved application
//! (`.sjb`) holds, so that symjit can read it back (`Application::from_json`), and which readers
//! outside symjit can use for the MIR. Each part writes and reads its own JSON (`Storage::save_json`
//! and `load_json`, as `save` and `load_with_version` for the `.sjb`): `Application` the file,
//! `Program` its `program`, `Config` its `config`, `Builder` its `builder`, `Mir` its `mir`.
//!
//! `Application::to_json` (and `save_json`) writes the MIR that `save` writes: the MIR before
//! complexification, or the complexified MIR after `complexify`. `Application::dump(path, "json")`
//! writes the MIR before complexification and `dump(path, "json-complex")` the MIR of real
//! operations (the complexified MIR of a complex application; a real application has one MIR, which
//! both write). `Application::sjb_mir_json` writes the same files from a saved application without
//! compiling it. Like the `.sjb` loader, `from_json` refuses a complexified MIR.
//!
//! Format version 1:
//!   format          "symjit-application"
//!   format_version  1
//!   symjit_version  the version of the symjit that wrote the file, e.g. "2.29.0"
//!   program         the program (`Program`):
//!     config        the configuration as symjit.toml spells it: `ty`, `options` (each option as set,
//!                   with `opt_level`, `stack_limit`, `num_args`, `direct_arena_operation`) and `debug`;
//!                   every bit of the configuration, not only the options in effect on the machine
//!                   that wrote it (`Config::to_exact_toml`)
//!     count_states, count_params, count_obs, count_diffs
//!                   the counts (a complex model counts two f64 values per number)
//!     count_loops   the number of loops
//!     builder       `count_loops`, `count_stack` (the stack slots), `consts` (the program's constant
//!                   pool) and `ft` (the names of the functions it calls, sorted)
//!   prepared        the kernels the application had prepared, prepared again on loading: `compiled`
//!                   (the scalar kernel was machine code), `fast`, `simd`
//!   mir             the MIR (`Mir`):
//!     complexified  whether `code` is a complexified MIR (complex numbers lowered to real pairs)
//!     code          the instructions, as serde writes `Instruction` (externally tagged)
//!     consts        the MIR's constant pool
//!     labels        label → instruction index, sorted by label (for readers: loading recomputes them)
//!   reals           the locations of a complex model that hold real numbers, sorted (Mem, Stack,
//!                   Param; then by index)
//!
//! Format version 2 (symjit 2.29.5) adds:
//!   producer        the library that wrote the file, e.g. "symjit 2.29.5" or "symjit-wasm 0.2.1"
//!   calls           the functions the program calls, name → kind (`Config::call_kind`: "builtin",
//!                   "unary", "binary", "unary_complex", "binary_complex", "sliced", "applet",
//!                   "self"), which `from_json` checks against its configuration's functions
//!
//! Format version 3 (symjit 2.31.2) adds the instruction `Select` (`IfElse` with the condition in a
//! register, `cond`) and the `Bi` operations `Min` and `Max`. A file without them is written as version 2, which older libraries read.
//!
//! `Application::dump(path, "json-wide")` writes, in the same format, the wide MIR (`promote` or
//! `dag`: the MIR with the registers of the AVX-512 kernel on x86-64, of the scalar and SIMD kernels on
//! AArch64 and RISC-V), complexified for a complex application, with one more field:
//!   pool            "wide"; `builder.count_stack` is the wide MIR's stack. `from_json` refuses it.
//!
//! A file may have a `function` object (`Function`), which describes what the program computes. The files
//! of the math library (`rust/libm/*.json`) have it:
//!   function
//!     name          the function's name, e.g. "sin"
//!     limits        for each argument (`Mem(0)`, `Mem(1)`...) a constant or null: the program is right only
//!                   for |x| < limit. **Outside it the result is wrong, without notice.**
//! `from_json` ignores it, as it does any field it does not know, and `to_json` does not write it: who
//! evaluates such a file alone must check the limits (symjit's kernels do, before they use the function).
//!
//! Every constant is its IEEE 754 bit pattern: "0x" and 16 hex digits, so that every value (NaN, the
//! infinities, -0.0) reads back exactly.
use anyhow::{anyhow, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashSet};

use super::super::config::{Config, COMPRESSED_ARGS_CAP};
use super::super::model::Program;
use super::super::runnable::SavedParts;
use super::super::symbol::Loc;
use super::super::utils::Storage;
use super::{Instruction, Mir};

pub const FORMAT: &str = "symjit-application";
/// the newest version, written for a MIR with a `Select`, `Min` or `Max`
pub const FORMAT_VERSION: usize = 3;
/// the version of the other files
pub const FORMAT_VERSION_BASE: usize = 2;

/// a double as its bit pattern, "0x" and 16 hex digits
pub fn const_bits(x: f64) -> String {
    format!("0x{:016x}", x.to_bits())
}

/// the double of a bit pattern `const_bits` wrote
pub fn parse_bits(s: &str) -> Result<f64> {
    match s.strip_prefix("0x") {
        Some(hex) if hex.len() == 16 => u64::from_str_radix(hex, 16)
            .map(f64::from_bits)
            .map_err(|_| anyhow!("invalid constant {:?}", s)),
        _ => Err(anyhow!(
            "invalid constant {:?} (\"0x\" and 16 hex digits)",
            s
        )),
    }
}

/// the constants of a list of bit patterns
pub fn parse_consts(consts: &[String]) -> Result<Vec<f64>> {
    consts.iter().map(|s| parse_bits(s)).collect()
}

/// What is read of a file's `mir` (the labels are recomputed)
#[derive(Deserialize)]
pub struct MirFile {
    pub complexified: bool,
    pub code: Vec<Instruction>,
    pub consts: Vec<String>,
}

/// A file's `function` (see above). Unknown fields are errors: a misspelt limit would be none.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Function {
    pub name: String,
    /// bit patterns
    pub limits: Vec<Option<String>>,
}

/// `value[name]`, or an error naming the missing field
pub fn field<'a>(value: &'a Value, name: &str) -> Result<&'a Value> {
    value
        .get(name)
        .ok_or_else(|| anyhow!("the JSON has no {:?}", name))
}

/// a location's sort key: kind (Mem, Stack, Param), then index (as `save_reals` orders them)
fn loc_key(l: &Loc) -> (u8, u32) {
    match l {
        Loc::Mem(i) => (1, *i),
        Loc::Stack(i) => (2, *i),
        Loc::Param(i) => (3, *i),
    }
}

/// a MIR's JSON (`Mir::save_json`)
pub fn mir_to_json(mir: &Mir) -> Result<Value> {
    let code: Vec<Instruction> = mir.code.iter().collect();
    let consts: Vec<String> = mir.consts.iter().map(|x| const_bits(*x)).collect();
    // sorted: the same MIR gives the same file
    let labels: BTreeMap<&String, &usize> = mir.labels.iter().collect();

    Ok(json!({
        "complexified": mir.code.is_complexified,
        "code": code,
        "consts": consts,
        "labels": labels,
    }))
}

/// the MIR of its JSON (`Mir::load_json`): the instructions and the constants; the labels are
/// recomputed (as `Mir::load_with_version` does)
pub fn mir_from_json(value: &Value, config: &Config) -> Result<Mir> {
    let MirFile {
        complexified,
        code,
        consts,
    } = MirFile::deserialize(value).map_err(|e| anyhow!("mir: {}", e))?;

    // the MIR writer's limits (it asserts them)
    for (ip, ins) in code.iter().enumerate() {
        let fits = match ins {
            Instruction::Call { num_args, .. } => *num_args < 32768,
            Instruction::LoadArgs { locs, .. } => locs.len() < COMPRESSED_ARGS_CAP,
            _ => true,
        };
        if !fits {
            return Err(anyhow!("mir: instruction {} has too many arguments", ip));
        }
    }

    let mut mir = Mir::new(config.clone());
    for ins in code.iter() {
        mir.push(ins.clone());
    }

    // what the binary MIR cannot hold (a register above Gen(63), an argument count above 63, ...)
    // comes back different
    if mir.code.iter().count() != code.len() {
        return Err(anyhow!("mir: the code cannot be encoded"));
    }
    for (ip, (ins, back)) in code.iter().zip(mir.code.iter()).enumerate() {
        if serde_json::to_value(ins)? != serde_json::to_value(&back)? {
            return Err(anyhow!(
                "mir: instruction {} cannot be encoded: {:?}",
                ip,
                ins
            ));
        }
    }
    mir.consts = parse_consts(&consts)?;
    mir.populate_labels();

    if complexified != mir.code.is_complexified {
        return Err(anyhow!(
            "mir: complexified is {}, but the code says {}",
            complexified,
            mir.code.is_complexified
        ));
    }

    Ok(mir)
}

/// the file of an application's parts (`Application::save_json`): its program, the mask of its
/// prepared kernels (as `save` writes it: 1 compiled, 2 fast, 4 simd), a MIR and the reals
pub fn application_to_json(
    prog: &Program,
    mask: usize,
    mir: &Mir,
    reals: &HashSet<Loc>,
    producer: &str,
    calls: &[(String, String)],
) -> Result<Value> {
    let mut reals: Vec<Loc> = reals.iter().copied().collect();
    reals.sort_by_key(loc_key);

    Ok(json!({
        "format": FORMAT,
        "format_version": if mir.needs_new_format() {
            FORMAT_VERSION
        } else {
            FORMAT_VERSION_BASE
        },
        "symjit_version": env!("CARGO_PKG_VERSION"),
        "producer": producer,
        "calls": calls.iter().cloned().collect::<BTreeMap<String, String>>(),
        "program": prog.save_json()?,
        "prepared": {
            "compiled": mask & 1 != 0,
            "fast": mask & 2 != 0,
            "simd": mask & 4 != 0,
        },
        "mir": mir.save_json()?,
        "reals": reals,
    }))
}

/// the parts of an application's file (`Application::load_json`): its program, the reals, the MIR
/// and the mask of the kernels to prepare
pub(crate) fn application_from_json(value: &Value, config: &Config) -> Result<SavedParts> {
    if value.get("format").and_then(Value::as_str) != Some(FORMAT) {
        return Err(anyhow!("not a {} file", FORMAT));
    }

    let version = field(value, "format_version")?
        .as_u64()
        .ok_or_else(|| anyhow!("format_version is not a number"))? as usize;

    if version == 0 || version > FORMAT_VERSION {
        return Err(anyhow!(
            "{} version {}: this symjit reads versions 1 to {}",
            FORMAT,
            version,
            FORMAT_VERSION
        ));
    }

    if let Some(pool) = value.get("pool").and_then(Value::as_str)
        && pool != "portable"
    {
        return Err(anyhow!(
            "the MIR of the {} pool (`dump(.., \"json-{}\")`) is for readers outside symjit; \
                 load the file of `dump(.., \"json\")`",
            pool,
            pool
        ));
    }

    let prog = Program::load_json(field(value, "program")?, config, version)?;
    let mir = Mir::load_json(field(value, "mir")?, prog.config(), version)?;
    let reals: Vec<Loc> = serde_json::from_value(field(value, "reals")?.clone())?;

    let prepared = field(value, "prepared")?;
    let mut mask = 0;
    for (bit, name) in [(1, "compiled"), (2, "fast"), (4, "simd")] {
        if field(prepared, name)?
            .as_bool()
            .ok_or_else(|| anyhow!("prepared: {} is not a boolean", name))?
        {
            mask |= bit;
        }
    }

    // format 2: the library that wrote the file and the kinds of the functions it calls
    let producer = match value.get("producer") {
        Some(p) => p
            .as_str()
            .ok_or_else(|| anyhow!("producer is not a string"))?
            .to_string(),
        None => String::new(),
    };
    let calls = match value.get("calls") {
        Some(c) if version >= 2 => {
            let map: BTreeMap<String, String> =
                serde_json::from_value(c.clone()).map_err(|e| anyhow!("calls: {}", e))?;
            Some(map.into_iter().collect())
        }
        _ => None,
    };

    Ok(SavedParts {
        prog,
        reals: reals.into_iter().collect(),
        mir,
        mask,
        producer,
        calls,
    })
}
