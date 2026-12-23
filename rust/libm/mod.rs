//! The math library: transcendental functions as fragments of MIR, for the kernels to compute them
//! inline (2.32) instead of calling the C library once per lane.
//!
//! A fragment (`<name>.json`) is real, straight-line MIR that reads its argument from `Mem(0)`, writes
//! the result to `Mem(1)` and has a register for each value, whatever their number: `DagAllocator::fragment`
//! makes it the body of a funclet with the registers of a kernel, without using memory. The files are
//! made from the generic functions of `source.rs`, which the tests check:
//!
//! ```text
//! SYMJIT_LIBM_WRITE=1 cargo test --release --lib libm::tests::up_to_date
//! ```
#![cfg_attr(not(test), allow(dead_code))] // until the pass that inlines the calls (2.32, step 4)

use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

use super::dag::DagAllocator;
use super::mir::{json, Instruction};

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
