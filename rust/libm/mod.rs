//! The math library: transcendental functions as fragments of MIR, for the kernels to compute them
//! inline (`inline`; the options `inline_math`, `inline_math_all`) instead of calling the C library
//! once per lane.
//!
//! A fragment (`<name>.json`) is real, straight-line MIR that reads its argument from `Mem(0)`, writes
//! the result to `Mem(1)` and has a register for each value, whatever their number: `DagAllocator::fragment`
//! makes it the body of a funclet with the registers of a kernel, without using memory. The files are
//! made from the generic functions of `source.rs`, which the tests check:
//!
//! ```text
//! SYMJIT_LIBM_WRITE=1 cargo test --release --lib libm::tests::up_to_date
//! ```

use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

use super::bridge::Pool;
use super::config::Config;
use super::dag::DagAllocator;
use super::mir::{json, BinOp, Instruction, Mir, UniOp};
use super::utils::Reg;

#[cfg(test)]
mod source;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod trace;

macro_rules! files {
    ($($name:literal),*) => {
        const FILES: &[(&str, &str)] = &[$(($name, include_str!(concat!($name, ".json")))),*];
    };
}

files!["exp", "ln", "log10", "sin", "cos", "sinh", "cosh", "tanh", "coth", "sech", "csch"];

/// a fragment as its file has it
#[derive(Serialize, Deserialize)]
struct File {
    name: String,
    /// for |x| >= limit, infinities and NaN the kernels call the C function
    limit: Option<f64>,
    /// bit patterns (`json::const_bits`)
    consts: Vec<String>,
    code: Vec<Instruction>,
}

/// A function of the library. The indices of the constants in `code` are those of `consts`.
pub struct Fragment {
    pub name: String,
    pub limit: Option<f64>,
    pub consts: Vec<f64>,
    pub code: Vec<Instruction>,
}

impl Fragment {
    fn parse(text: &str) -> Result<Fragment> {
        let file: File = serde_json::from_str(text)?;
        let consts: Result<Vec<f64>> = file.consts.iter().map(|c| json::parse_bits(c)).collect();
        Ok(Fragment {
            name: file.name,
            limit: file.limit,
            consts: consts?,
            code: file.code,
        })
    }

    /// The body of its funclet (argument and result in `Ret`) with the registers of `dag`
    pub fn body(&self, dag: &DagAllocator) -> Result<Vec<Instruction>> {
        dag.fragment(&self.code, 1, 1)
            .with_context(|| format!("the math function {}", self.name))
    }
}

/// The library's function `name` (symjit's names: `ln` is the natural logarithm and `log10` the
/// decimal one; what `log` means is the caller's to know), read at its first use in a thread
pub fn fragment(name: &str) -> Option<Rc<Fragment>> {
    thread_local! {
        static READ: RefCell<HashMap<&'static str, Rc<Fragment>>> = RefCell::default();
    }
    let (name, text) = FILES.iter().find(|(n, _)| *n == name)?;
    Some(READ.with_borrow_mut(|read| {
        read.entry(name)
            .or_insert_with(|| Rc::new(Fragment::parse(text).expect("a valid fragment")))
            .clone()
    }))
}

/// The labels of the inlined functions (`@libm_<name>`) and of the pass: reserved (`Mir::validate`)
pub const PREFIX: &str = "@libm_";

/// The library's function that a call of `op` in a real program is, if any: not a function of the
/// user's (`Defuns`), which shadows the built-in one. `log` is the decimal logarithm (as in
/// `VirtualTable`): the front ends where it is the natural one call `ln`.
fn library_name<'a>(config: &Config, op: &'a str) -> Option<&'a str> {
    if config.user_func(op).is_some() {
        return None;
    }
    let name = if op == "log" { "log10" } else { op };
    FILES.iter().any(|(n, _)| *n == name).then_some(name)
}

/// The function's body (`Fragment::body`) with the registers of `pool`, kept for the next kernel
fn body(name: &str, config: &Config, pool: Pool) -> Result<Rc<Vec<Instruction>>> {
    type Bodies = HashMap<(String, u32, bool), Rc<Vec<Instruction>>>;
    thread_local! {
        static BODIES: RefCell<Bodies> = RefCell::default();
    }
    let dag = DagAllocator::new(config, pool);
    let (registers, spares) = dag.registers();
    let key = (name.to_string(), registers, spares);
    if let Some(body) = BODIES.with_borrow(|b| b.get(&key).cloned()) {
        return Ok(body);
    }
    let body = Rc::new(fragment(name).unwrap().body(&dag)?);
    BODIES.with_borrow_mut(|b| b.insert(key, body.clone()));
    Ok(body)
}

/// A constant pool to add to
struct Consts {
    values: Vec<f64>,
    index: HashMap<u64, u32>, // by bit pattern
}

impl Consts {
    fn new(values: Vec<f64>) -> Consts {
        let index = values.iter().enumerate();
        let index = index.map(|(i, v)| (v.to_bits(), i as u32)).collect();
        Consts { values, index }
    }

    /// the index of `v`, added if missing
    fn index(&mut self, v: f64) -> u32 {
        *self.index.entry(v.to_bits()).or_insert_with(|| {
            self.values.push(v);
            self.values.len() as u32 - 1
        })
    }
}

/// `mir`, a finished MIR (allocated and compacted) of a real program, with its calls of the library's
/// functions computed inline: each `call sin` becomes `call @libm_sin`, a funclet at the end of the
/// code (one for each function, with the registers of `pool`); None if it has no such call.
///
/// Both calls have the argument and result in `Ret`, and the allocators keep nothing in other
/// registers across a call. A function with a limit (`sin`, `cos`) is called so:
///
/// ```text
/// if |x| < limit goto @libm_in_<k>      (in a SIMD kernel, if all lanes are)
/// call sin; goto @libm_out_<k>
/// @libm_in_<k>:   call @libm_sin
/// @libm_out_<k>:
/// ```
///
/// A SIMD kernel whose lanes differ there leaves these rows to the scalar kernel, or with
/// `simd_branch` calls the C function for all of them.
pub fn inline(mir: &Mir, config: &Config, pool: Pool) -> Result<Option<Mir>> {
    let named = |q: &Instruction| match q {
        Instruction::Call { label, num_args: 1 } => {
            library_name(config, label).map(|n| n.to_string())
        }
        _ => None,
    };
    if !mir.code.iter().any(|q| named(&q).is_some()) {
        return Ok(None);
    }

    let mut out = Mir::new(mir.config.clone());
    out.count_stack = mir.count_stack;
    out.code.is_complexified = mir.code.is_complexified;
    let mut consts = Consts::new(mir.consts.clone());
    let mut names: Vec<String> = Vec::new(); // the functions used, in order

    for (k, q) in mir.code.iter().enumerate() {
        let Some(name) = named(&q) else {
            out.code.push(&q);
            continue;
        };
        let inlined = Instruction::Call {
            label: format!("{PREFIX}{name}"),
            num_args: 0,
        };
        if let Some(limit) = fragment(&name).unwrap().limit {
            let (inside, after) = (format!("{PREFIX}in_{k}"), format!("{PREFIX}out_{k}"));
            let (a, l) = (Reg::Gen(0), Reg::Gen(1));
            out.code.push(&Instruction::Uni {
                op: UniOp::Abs,
                dst: a,
                s1: Reg::Ret,
            });
            out.code.push(&Instruction::LoadConst {
                dst: l,
                idx: consts.index(limit),
            });
            out.code.push(&Instruction::Bi {
                op: BinOp::LittleThan, // false for a NaN
                dst: a,
                s1: a,
                s2: l,
            });
            out.branch_if(a, &inside, true);
            out.code.push(&q);
            out.branch(&after);
            out.set_label(&inside);
            out.code.push(&inlined);
            out.set_label(&after);
        } else {
            out.code.push(&inlined);
        }
        if !names.contains(&name) {
            names.push(name);
        }
    }

    let end = format!("{PREFIX}end");
    out.branch(&end);
    for name in names.iter() {
        out.set_label(&format!("{PREFIX}{name}"));
        let frag = fragment(name).unwrap();
        for q in body(name, config, pool)?.iter() {
            let mut q = q.clone();
            if let Instruction::LoadConst { idx, .. } | Instruction::LoadConstMath { idx, .. } =
                &mut q
            {
                *idx = consts.index(frag.consts[*idx as usize]);
            }
            out.code.push(&q);
        }
        out.branch(".ret");
    }
    out.set_label(&end);
    out.consts = consts.values;
    out.populate_labels();
    Ok(Some(out))
}
