//! Fixes of 2.29.5 for errors that panicked or gave silent wrong values:
//! - Symbolica's instruction text: truncated text, a constant that is not a number, or a
//!   constant or parameter index out of range is an error (before: panics, a skipped constant,
//!   reads past the parameters);
//! - `ty = "bytecode"`: `evaluate`, `evaluate_single` and `evaluate_matrix` run the interpreter
//!   (before: the outputs were left as they were), which runs user functions and recursion
//!   (before: a panic), up to `MAX_RECURSION` deep;
//! - `Config::set_defuns` twice adds the functions (before: a panic), and a cloned `Defuns` is
//!   freed once;
//! - the real `arg` is 0 or π (before: always 0).
mod common;
use common::base_config;

use anyhow::Result;
use std::panic::{catch_unwind, AssertUnwindSafe};
use symjit::{Application, Compiler, Complex, Composer, Config, Defuns, Slot, Translator};

const TEXT: &str = "([('fun', ('out', 0), sin, [], [('param', 0)], False), \
    ('add', ('out', 1), [('param', 0), ('const', 0)], 0), \
    ('mul', ('out', 2), [('param', 1), ('const', 1)], 0)], 0, [1.5, -2/3])";

fn config(bytecode: bool, defuns: Option<Defuns>) -> Config {
    let base = base_config();
    let mut config = if bytecode {
        Config::from_name("bytecode", base.opt).unwrap()
    } else {
        base
    };
    config.set_complex(false);
    if let Some(d) = defuns {
        config.set_defuns(d);
    }
    config
}

fn translate(text: &str, num_params: usize, c: Config) -> Result<Application> {
    Compiler::with_config(c).translate(text.to_string(), num_params)
}

#[test]
fn truncated_text_is_an_error() {
    for n in 0..TEXT.len() {
        let text = &TEXT[..n];
        let r = catch_unwind(AssertUnwindSafe(|| translate(text, 2, config(false, None))));
        match r {
            Ok(r) => assert!(r.is_err(), "{n}: {text}"),
            Err(_) => panic!("{n}: panicked on {text:?}"),
        }
    }
    assert!(translate(TEXT, 2, config(false, None)).is_ok());
}

#[test]
fn bad_constants_are_errors() {
    let add =
        |args: &str, consts: &str| format!("([('add', ('out', 0), [{args}], 0)], 0, [{consts}])");
    for (text, message) in [
        (
            add("('param', 0), ('const', 3)", "1.5"),
            "constant 3 is not defined",
        ),
        (
            add("('param', 0), ('const', 0)", ""),
            "constant 0 is not defined",
        ),
        (
            add("('param', 0), ('const', 0)", "'1'"),
            "constant 0: expects a number",
        ),
        (
            add("('param', 0), ('const', 1)", "1, '2'"),
            "constant 1: expects a number",
        ),
    ] {
        for direct in [false, true] {
            let mut c = config(false, None);
            c.set_direct(direct);
            match translate(&text, 2, c) {
                Ok(_) => panic!("{text}: compiled"),
                Err(e) => assert!(e.to_string().contains(message), "{text}: {e}"),
            }
        }
    }
    // a comma before the bracket adds no constant
    let app = translate(
        &add("('param', 0), ('const', 0)", "1.5,"),
        1,
        config(false, None),
    )
    .unwrap();
    let mut outs = [f64::NAN];
    app.evaluate(&[2.0], &mut outs);
    assert_eq!(outs[0], 3.5);
}

#[test]
fn num_params_is_a_minimum() {
    // `num_params` (Python's `compile_evaluator(.., num_params=1)`, the default for instruction
    // text) is the least number of parameters, not the most: a program using more compiles
    for direct in [false, true] {
        let mut c = config(false, None);
        c.set_direct(direct);
        let app = translate(
            "([('add', ('out', 0), [('param', 2), ('param', 0)], 0)], 0, [])",
            1,
            c,
        )
        .unwrap();
        let mut outs = [f64::NAN];
        app.evaluate(&[1.0, 10.0, 100.0], &mut outs);
        assert_eq!(outs[0], 101.0, "direct {direct}");
    }
}

extern "C" fn plus(x: f64, y: f64) -> f64 {
    x + 10.0 * y
}

#[test]
fn bytecode_evaluates() -> Result<()> {
    let p = [0.5, 3.0];
    let expected = [0.5f64.sin(), 2.0, -2.0];
    let app = translate(TEXT, 2, config(true, None))?;
    let mut outs = [f64::NAN; 3];
    app.evaluate(&p, &mut outs);
    assert_eq!(outs, expected);
    assert_eq!(app.evaluate_single(&p), expected[0]);

    let args = [0.5, 3.0, 1.0, -1.0];
    let mut outs = [f64::NAN; 6];
    app.evaluate_matrix(&args, &mut outs, 2);
    assert_eq!(outs[..3], expected);
    assert_eq!(outs[3..], [1f64.sin(), 2.5, 2.0 / 3.0]);

    // user functions, plain and sliced
    let text = "([('external_fun', ('out', 0), f, [('param', 0), ('param', 1)])], 0, [])";
    let mut d = Defuns::new();
    d.add_binary("f", plus);
    let mut outs = [f64::NAN];
    translate(text, 2, config(true, Some(d)))?.evaluate(&[1.0, 2.0], &mut outs);
    assert_eq!(outs[0], 21.0);
    let mut d = Defuns::new();
    d.add_sliced_func::<f64>("f", Box::new(Box::new(|a: &[f64]| a[0] + 10.0 * a[1])))?;
    let mut outs = [f64::NAN];
    translate(text, 2, config(true, Some(d)))?.evaluate(&[1.0, 2.0], &mut outs);
    assert_eq!(outs[0], 21.0);
    Ok(())
}

/// f(x) = x == 0 ? 1 : x * f(x - 1), or (`endless`) f(x) = f(x - 1)
fn factorial(bytecode: bool, endless: bool) -> Result<Application> {
    let mut df = Defuns::new();
    df.add_self("f");
    let mut ev = Translator::new(config(bytecode, Some(df)));
    ev.set_num_params(1);
    ev.append_constant(Complex::new(-1.0, 0.0))?;
    ev.append_constant(Complex::new(1.0, 0.0))?;
    if endless {
        ev.append_add(&Slot::Temp(0), &[Slot::Param(0), Slot::Const(0)], 0)?;
        ev.append_fun(&Slot::Out(0), "f", &[Slot::Temp(0)], false)?;
        return ev.compile();
    }
    ev.append_if_else(&Slot::Param(0), 5)?;
    ev.append_add(&Slot::Temp(0), &[Slot::Param(0), Slot::Const(0)], 0)?;
    ev.append_fun(&Slot::Temp(1), "f", &[Slot::Temp(0)], false)?;
    ev.append_mul(&Slot::Temp(2), &[Slot::Param(0), Slot::Temp(1)], 0)?;
    ev.append_goto(7)?;
    ev.append_label(5)?;
    ev.append_assign(&Slot::Temp(3), &Slot::Const(1))?;
    ev.append_label(7)?;
    ev.append_join(
        &Slot::Out(0),
        &Slot::Param(0),
        &Slot::Temp(2),
        &Slot::Temp(3),
    )?;
    ev.compile()
}

#[test]
fn the_interpreter_runs_recursion() -> Result<()> {
    let mut app = factorial(false, false)?;
    let mut outs = [f64::NAN];
    app.interpret(&[6.0], &mut outs);
    assert_eq!(outs[0], 720.0);
    let app = factorial(true, false)?;
    assert_eq!(app.evaluate_single(&[10.0]), 3628800.0);

    // too deep: an error, NaN through `interpret` and `evaluate`
    let mut app = factorial(false, true)?;
    let e = app.try_interpret(&[1.0], &mut outs).unwrap_err();
    assert!(e.to_string().contains("recursion deeper than"), "{e}");
    app.interpret(&[1.0], &mut outs);
    assert!(outs[0].is_nan());
    let app = factorial(true, true)?;
    assert!(app.evaluate_single(&[1.0]).is_nan());
    Ok(())
}

#[test]
fn set_defuns_twice_adds_the_functions() -> Result<()> {
    let mut d = Defuns::new();
    d.add_sliced_func::<f64>("f", Box::new(Box::new(|a: &[f64]| 2.0 * a[0])))?;
    let mut e = Defuns::new();
    e.add_sliced_func::<f64>("g", Box::new(Box::new(|a: &[f64]| a[0] + 1.0)))?;
    // a clone shares the closures: dropping both frees them once
    drop(e.clone());

    let mut c = config(false, Some(d));
    c.set_defuns(e);
    let text = "([('external_fun', ('out', 0), f, [('param', 0)]), \
        ('external_fun', ('out', 1), g, [('param', 0)])], 0, [])";
    let app = translate(text, 1, c)?;
    let mut outs = [f64::NAN; 2];
    app.evaluate(&[3.0], &mut outs);
    assert_eq!(outs, [6.0, 4.0]);
    Ok(())
}

#[test]
fn real_arg_is_zero_or_pi() -> Result<()> {
    let pi = std::f64::consts::PI;
    for bytecode in [false, true] {
        let app = translate(
            "([('fun', ('out', 0), arg, [], [('param', 0)], True)], 0, [])",
            1,
            config(bytecode, None),
        )?;
        let got: Vec<f64> = [-2.0, 2.0, -0.0, 0.0, f64::INFINITY, f64::NEG_INFINITY]
            .iter()
            .map(|x| app.evaluate_single(&[*x]))
            .collect();
        assert_eq!(got, [pi, 0.0, pi, 0.0, 0.0, pi], "bytecode = {bytecode}");
        assert!(app.evaluate_single(&[f64::NAN]).is_nan());
    }
    Ok(())
}
