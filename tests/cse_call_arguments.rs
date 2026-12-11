//! Common-subexpression elimination of calls with two arguments. `Block::break_call_binary`
//! cached a call's result under `(op, hash(left) ^ (hash(right) + 1))`. That key ignores the
//! order of the arguments whenever both hashes are even (`f(x, y)` and `f(y, x)` merged), and
//! `hash(x) ^ (hash(x) + 1)` depends only on the trailing one bits of `hash(x)` (`f(x, x)` and
//! `f(y, y)` merged). The hashes come from the variables' names, so which calls were merged
//! depended on the names: in Symbolica, `[x^b, b^x, x^x, b^b]` at (2, 3) gave `[8, 8, 4, 4]`.
//! CSE is on by default (and in Symbolica). A call is not commutative: the key now hashes the
//! arguments in order (`Node::hash_call`).
mod common;
use common::base_config;

use anyhow::Result;
use num_complex::Complex;
use symjit::{Composer, Defuns, Slot, Translator};

const N: usize = 8;

#[derive(Clone, Copy, PartialEq)]
enum Call {
    Power,      // `powf`: the built-in `power`
    Atan2,      // a built-in binary function by name
    Sliced,     // a user function (`add_sliced_func`, as Symbolica registers them)
}

fn user(args: &[f64]) -> f64 {
    args[0] - 2.0 * args[1]
}

/// out[N i + j] = call(p_i, p_j), for every ordered pair (i, j).
fn compile(call: Call, complex: bool, cse: bool) -> Result<symjit::Application> {
    let mut config = base_config();
    config.set_complex(complex);
    config.set_cse(cse);
    if call == Call::Sliced {
        let mut defuns = Defuns::new();
        defuns.add_sliced_func::<f64>("user", Box::new(Box::new(user)))?;
        config.set_defuns(defuns);
    }
    let mut t = Translator::new(config);
    t.set_num_params(N);
    for i in 0..N {
        for j in 0..N {
            let (lhs, x, y) = (Slot::Out(N * i + j), Slot::Param(i), Slot::Param(j));
            match call {
                Call::Power => t.append_powf(&lhs, &x, &y, false)?,
                Call::Atan2 => t.append_fun(&lhs, "atan2", &[x, y], false)?,
                Call::Sliced => t.append_fun(&lhs, "user", &[x, y], false)?,
            }
        }
    }
    t.compile()
}

fn params() -> [f64; N] {
    [2.0, 3.0, 1.5, 0.5, 5.0, 1.25, 2.5, 0.75]
}

fn check_real(call: Call, want: impl Fn(f64, f64) -> f64) -> Result<()> {
    let p = params();
    for cse in [true, false] {
        let app = compile(call, false, cse)?;
        for matrix in [false, true] {
            let mut outs = [f64::NAN; N * N];
            if matrix {
                app.evaluate_matrix(&p, &mut outs, 1);
            } else {
                app.evaluate(&p, &mut outs);
            }
            for i in 0..N {
                for j in 0..N {
                    let (got, want) = (outs[N * i + j], want(p[i], p[j]));
                    assert!(
                        (got - want).abs() <= 1e-12 * want.abs(),
                        "cse = {cse}, matrix = {matrix}: call(p{i}, p{j}) = {got}, want {want}"
                    );
                }
            }
        }
    }
    Ok(())
}

#[test]
fn power_with_swapped_or_equal_arguments() -> Result<()> {
    check_real(Call::Power, f64::powf)
}

#[test]
fn atan2_with_swapped_or_equal_arguments() -> Result<()> {
    check_real(Call::Atan2, f64::atan2)
}

#[test]
fn user_function_with_swapped_or_equal_arguments() -> Result<()> {
    check_real(Call::Sliced, |x, y| user(&[x, y]))
}

#[test]
fn complex_power_with_swapped_or_equal_arguments() -> Result<()> {
    let p = params().map(|v| Complex::new(v, 0.5 * v - 1.0));
    for cse in [true, false] {
        let app = compile(Call::Power, true, cse)?;
        let mut outs = [Complex::new(f64::NAN, f64::NAN); N * N];
        app.evaluate(&p, &mut outs);
        for i in 0..N {
            for j in 0..N {
                let (got, want) = (outs[N * i + j], p[i].powc(p[j]));
                assert!(
                    (got - want).norm() <= 1e-12 * want.norm(),
                    "cse = {cse}: p{i}^p{j} = {got}, want {want}"
                );
            }
        }
    }
    Ok(())
}
