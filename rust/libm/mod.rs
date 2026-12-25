//! The math library: transcendental functions as fragments of MIR, for the kernels to compute them
//! inline (`inline`; the options `inline_math`, `inline_math_all`) instead of calling the C library
//! once per lane.
//!
//! A fragment (`<name>.json`) is a "symjit-application" file (`mir/json.rs`), a program that
//! `Application::from_json` can load too, with a `function` object: its name and the limits of its arguments.
//! It is real, straight-line MIR that reads its argument from `Mem(0)` and writes the result to `Mem(1)`.
//! Its register numbers do not matter: `DagAllocator::fragment` makes it the body of a funclet with the
//! registers of a kernel, without using memory. (Loaded alone, a file is right only below its limits; the
//! options in it, `dag` among them, are for that case only.) A complex
//! function (`cplx_<name>`) reads the parts of its argument from `Mem(0)` and `Mem(1)` and writes those
//! of the result to `Mem(2)` and `Mem(3)`; it is real MIR too, for complexified kernels. A fragment calls
//! nothing: on ARM and RISC-V the return address of such a leaf is kept in a register that a second
//! call would overwrite, and no funclet may call a C function. So the complex functions contain the
//! code of the real ones they need. The files are made from the generic functions of `source.rs`, which
//! the tests check:
//!
//! ```text
//! SYMJIT_LIBM_WRITE=1 cargo test --release --lib libm::tests::up_to_date
//! ```

use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

use anyhow::{anyhow, Context, Result};
use serde::Deserialize;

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

files![
    "exp",
    "ln",
    "log10",
    "sin",
    "cos",
    "sinh",
    "cosh",
    "tanh",
    "coth",
    "sech",
    "csch",
    "tan",
    "cot",
    "sec",
    "csc",
    "arctan",
    "arctanh",
    "cplx_exp",
    "cplx_sin",
    "cplx_cos",
    "cplx_sinh",
    "cplx_cosh",
    "cplx_tanh",
    "cplx_coth",
    "cplx_sech",
    "cplx_csch",
    "cplx_ln",
    "cplx_log10",
    "cplx_tan",
    "cplx_cot",
    "cplx_sec",
    "cplx_csc",
    "cplx_arctan",
    "cplx_arctanh",
    "cplx_exp_re",
    "cplx_sin_re",
    "cplx_cos_re",
    "cplx_sinh_re",
    "cplx_cosh_re",
    "cplx_tanh_re",
    "cplx_coth_re",
    "cplx_sech_re",
    "cplx_csch_re",
    "cplx_ln_re",
    "cplx_log10_re",
    "cplx_tan_re",
    "cplx_cot_re",
    "cplx_sec_re",
    "cplx_csc_re",
    "cplx_arctan_re",
    "cplx_arctanh_re"
];

/// What is read of a fragment's file, a "symjit-application" file (`mir/json.rs`); the rest of it is
/// for `Application::from_json`, which can load the file as a program of its own
#[derive(Deserialize)]
struct File {
    format: String,
    format_version: usize,
    function: json::Function,
    mir: json::MirFile,
}

/// A function of the library. The indices of the constants in `code` are those of `consts`.
pub struct Fragment {
    pub name: String,
    /// for |x| >= limit, infinities and NaN the kernels call the C function; of the argument, or of its
    /// real and imaginary parts
    pub limits: [Option<f64>; 2],
    pub consts: Vec<f64>,
    pub code: Vec<Instruction>,
}

impl Fragment {
    fn parse(text: &str) -> Result<Fragment> {
        let file: File = serde_json::from_str(text)?;
        if file.format != json::FORMAT || file.format_version > json::FORMAT_VERSION {
            return Err(anyhow!(
                "a file of format {:?}, version {}",
                file.format,
                file.format_version
            ));
        }
        if file.mir.complexified {
            return Err(anyhow!("a fragment is real MIR"));
        }
        let mut frag = Fragment {
            name: file.function.name,
            limits: [None; 2],
            consts: json::parse_consts(&file.mir.consts)?,
            code: file.mir.code,
        };
        let limits = file.function.limits;
        if limits.len() != frag.count_args() {
            return Err(anyhow!("{}: {} limits", frag.name, limits.len()));
        }
        for (to, limit) in frag.limits.iter_mut().zip(limits) {
            *to = limit.map(|l| json::parse_bits(&l)).transpose()?;
        }
        Ok(frag)
    }

    /// the arguments, and as many results: one, or the two parts of a complex number
    fn count_args(&self) -> usize {
        if self.name.starts_with("cplx_") { 2 } else { 1 }
    }

    /// The body of its funclet (argument and result in `Ret`; of a complex function, their imaginary
    /// parts in `Temp`) with the registers of `dag` (`DagAllocator::for_funclets`)
    pub fn body(&self, dag: &DagAllocator) -> Result<Vec<Instruction>> {
        let n = self.count_args() as u32;
        dag.fragment(&self.code, n, n)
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

/// The library's function that a call of `op` is, if any: not a function of the user's (`Defuns`),
/// which shadows the built-in one. In a real program `log` is the decimal logarithm (as in
/// `VirtualTable`): the front ends where it is the natural one call `ln`. In a complex program every
/// function is the complex one, as for `Mir::find_op`, and `log` the natural logarithm.
fn library_name(config: &Config, op: &str) -> Option<&'static str> {
    if config.user_func(op).is_some() {
        return None;
    }
    let name = match op {
        "log" if config.is_complex() => "cplx_ln",
        _ if config.is_complex() => &format!("cplx_{op}"),
        "log" => "log10",
        op => op,
    };
    let known = |n: &&str| *n == name && !n.ends_with(REAL);
    FILES.iter().map(|(n, _)| *n).find(known)
}

/// The suffix of a complex function's fragment for real arguments (an imaginary part of 0 or -0), with
/// the limits of the function's own fragment. For any other argument, e.g. if its file is loaded alone,
/// the imaginary part of the result is meaningless (often that of the argument, or its negative)
const REAL: &str = "_re";

/// The fragment of the complex function `name` for real arguments
fn real_fragment(name: &str) -> &'static str {
    let is = |n: &&str| n.strip_suffix(REAL) == Some(name);
    let names = FILES.iter().map(|(n, _)| *n);
    names.into_iter().find(is).expect("every complex function has one")
}

/// Whether a SIMD kernel takes the conditional branch to `label` if all lanes have the condition and
/// otherwise goes on, also without `simd_branch` (with which it does so for every label): it
/// chooses between two ways to compute the same value
pub fn any_lanes(label: &str) -> bool {
    label.strip_prefix(PREFIX).is_some_and(|l| l.starts_with("re_"))
}

/// The function's body (`Fragment::body`) with the registers of `pool`, kept for the next kernel
fn body(name: &str, config: &Config, pool: Pool) -> Result<Rc<Vec<Instruction>>> {
    type Bodies = HashMap<(String, u32, bool), Rc<Vec<Instruction>>>;
    thread_local! {
        static BODIES: RefCell<Bodies> = RefCell::default();
    }
    let dag = DagAllocator::for_funclets(config, pool);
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

/// `mir`, a finished MIR (allocated and compacted; of a complex program, also complexified), with its
/// calls of the library's functions computed inline: each `call sin` becomes `call @libm_sin`, a funclet at the end of the
/// code (one for each function, with the registers of `pool`); None if it has no such call.
///
/// Both calls have the argument and result in `Ret` (complexified, in `Ret` and `Temp`), and the
/// allocators keep nothing in other registers across a call. A function with a limit (`sin`, `cos`, the
/// complex ones: |x| < limit is |re z| < limit and |im z| < limit_im) is called so, outside the
/// funclet, which may not call the C function:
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
///
/// The arguments of a complex program are often real numbers, which symjit cannot know (parameters that
/// nobody marked, values from memory). So a complex function has a second funclet for them
/// (`cplx_sin_re`, less than half the work), and a test before the one above:
///
/// ```text
/// if |re z| < limit and im z = 0 goto @libm_re_<k>     (if all lanes are; else on, whatever the kernel;
///                                                       with `inline_math_all` as the other test)
/// ...
/// @libm_re_<k>:   call @libm_cplx_sin_re; goto @libm_out_<k>
/// ```
pub fn inline(mir: &Mir, config: &Config, pool: Pool) -> Result<Option<Mir>> {
    let named = |q: &Instruction| match q {
        Instruction::Call { label, num_args: 1 } => {
            library_name(config, label)
        }
        _ => None,
    };
    if config.is_complex() != mir.code.is_complexified {
        return Err(anyhow!("math functions are inlined in real MIR"));
    }
    if !mir.code.iter().any(|q| named(&q).is_some()) {
        return Ok(None);
    }

    let mut out = Mir::new(mir.config.clone());
    out.count_stack = mir.count_stack;
    out.code.is_complexified = mir.code.is_complexified;
    let mut consts = Consts::new(mir.consts.clone());
    let mut names: Vec<&str> = Vec::new(); // the functions used, in order

    for (k, q) in mir.code.iter().enumerate() {
        let Some(name) = named(&q) else {
            out.code.push(&q);
            continue;
        };
        let inlined = |name: &str| Instruction::Call {
            label: format!("{PREFIX}{name}"),
            num_args: 0,
        };
        let frag = fragment(name).unwrap();
        let label = |part: &str| format!("{PREFIX}{part}_{k}");
        // `inline_math_all`: a block of rows with real and complex arguments is left to the scalar kernel,
        // which takes for each row the function that the other kernels take for it alone: the same bits
        let real = if config.inline_math_all() { "real" } else { "re" };
        let (inside, real, after) = (label("in"), label(real), label("out"));
        let (a, b, l) = (Reg::Gen(0), Reg::Gen(1), Reg::Gen(2));
        let bi = |op, dst, s1, s2| Instruction::Bi { op, dst, s1, s2 };
        // dst = |x| < limit, false for a NaN
        let below = |consts: &mut Consts, dst, x, limit| {
            let idx = consts.index(limit);
            [
                Instruction::Uni {
                    op: UniOp::Abs,
                    dst,
                    s1: x,
                },
                Instruction::LoadConst { dst: l, idx },
                bi(BinOp::LittleThan, dst, dst, l),
            ]
        };
        let mut used = vec![name];
        match frag.limits {
            [None, _] => out.code.push(&inlined(name)),
            [Some(limit), limit_im] => {
                for q in below(&mut consts, a, Reg::Ret, limit) {
                    out.code.push(&q);
                }
                if let Some(limit_im) = limit_im {
                    let of_real = real_fragment(name);
                    let idx = consts.index(0.0);
                    out.code.push(&Instruction::LoadConst { dst: l, idx });
                    out.code.push(&bi(BinOp::Equal, b, Reg::Temp, l));
                    out.code.push(&bi(BinOp::And, b, a, b));
                    out.branch_if(b, &real, true);
                    for q in below(&mut consts, b, Reg::Temp, limit_im) {
                        out.code.push(&q);
                    }
                    out.code.push(&bi(BinOp::And, a, a, b));
                    out.branch_if(a, &inside, true);
                    out.code.push(&q);
                    out.branch(&after);
                    out.set_label(&real);
                    out.code.push(&inlined(of_real));
                    used.push(of_real);
                } else {
                    out.branch_if(a, &inside, true);
                    out.code.push(&q);
                }
                out.branch(&after);
                out.set_label(&inside);
                out.code.push(&inlined(name));
                out.set_label(&after);
            }
        }
        for name in used {
            if !names.contains(&name) {
                names.push(name);
            }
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
