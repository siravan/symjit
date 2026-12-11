//! A user function shadows the built-in function of the same name (`erf`, `gamma`, `tan`, ...),
//! through every route a call takes: `Composer::append_fun` and `append_external_fun` on both
//! translators, and Symbolica's instruction text (`fun`, `external_fun`). Before, a call by a
//! built-in name was compiled as the built-in function (or, for a sliced function, called with
//! the wrong arguments), and `add_sliced_func` refused the name. A plain user function
//! (`add_unary`, `add_binary`) under a name that is not a built-in was called with the call's
//! number and argument count instead of its arguments. Operators (`abs`, `floor`, ...) cannot be
//! redefined: that is an error.
//!
//! `log`: through the `Composer` (Rust, Symbolica) `log` is the natural logarithm, in real and
//! complex programs alike (before, a real `log` was the decimal one); `log10` is the decimal
//! one. In models (SymPy, CellML JSON, `Expr`), a real `log` stays the decimal logarithm.
mod common;
use common::base_config;

use anyhow::Result;
use num_complex::Complex;
use symjit::{Compiler, Composer, Config, Defuns, Expr, Slot, Translator};

extern "C" fn my_unary(x: f64) -> f64 {
    100.0 + x
}

extern "C" fn my_binary(x: f64, y: f64) -> f64 {
    1000.0 * x + y
}

extern "C" fn my_cplx_unary(xr: f64, xi: f64, z: &mut Complex<f64>) {
    *z = Complex::new(100.0 + xr, xi);
}

fn config(complex: bool, direct: bool, defuns: Defuns) -> Config {
    let mut config = base_config();
    config.set_complex(complex);
    config.set_direct(direct);
    config.set_defuns(defuns);
    config
}

/// out0 = name(p0), or name(p0, p1), through `append_fun` or `append_external_fun`.
fn call(config: Config, name: &str, binary: bool, external: bool) -> Result<symjit::Application> {
    let mut t = Translator::new(config);
    t.set_num_params(2);
    let args: &[Slot] = if binary {
        &[Slot::Param(0), Slot::Param(1)]
    } else {
        &[Slot::Param(0)]
    };
    if external {
        t.append_external_fun(&Slot::Out(0), name, args)?;
    } else {
        t.append_fun(&Slot::Out(0), name, args, false)?;
    }
    t.compile()
}

fn real(app: &symjit::Application, p: [f64; 2]) -> f64 {
    let mut outs = [f64::NAN];
    app.evaluate(&p, &mut outs);
    outs[0]
}

const ROUTES: [(bool, bool); 4] = [(false, false), (false, true), (true, false), (true, true)];

#[test]
fn sliced_function_shadows_a_builtin() -> Result<()> {
    for name in ["erf", "gamma", "tan", "power", "atan2"] {
        for (direct, external) in ROUTES {
            let mut d = Defuns::new();
            d.add_sliced_func::<f64>(name, Box::new(Box::new(|a: &[f64]| 7.0 * a[0] + a[1])))?;
            let app = call(config(false, direct, d), name, true, external)?;
            let what = format!("{name}, direct = {direct}, external = {external}");
            assert_eq!(real(&app, [2.0, 3.0]), 17.0, "{what}");
        }
    }
    Ok(())
}

#[test]
fn plain_functions_shadow_builtins_and_take_any_name() -> Result<()> {
    for (name, binary) in [
        ("tan", false),
        ("erf", false),
        ("myfun", false),
        ("atan2", true),
        ("pair", true),
    ] {
        for (direct, external) in ROUTES {
            let mut d = Defuns::new();
            if binary {
                d.add_binary(name, my_binary);
            } else {
                d.add_unary(name, my_unary);
            }
            let app = call(config(false, direct, d), name, binary, external)?;
            let want = if binary { 2003.0 } else { 102.0 };
            let what = format!("{name}, direct = {direct}, external = {external}");
            assert_eq!(real(&app, [2.0, 3.0]), want, "{what}");
        }
    }
    Ok(())
}

#[test]
fn complex_function_shadows_a_builtin() -> Result<()> {
    for (direct, external) in ROUTES {
        let mut d = Defuns::new();
        d.add_unary_complex("tan", my_cplx_unary);
        let app = call(config(true, direct, d), "tan", false, external)?;
        let mut outs = [Complex::new(f64::NAN, f64::NAN)];
        app.evaluate(&[Complex::new(2.0, 0.5), Complex::new(0.0, 0.0)], &mut outs);
        assert_eq!(
            outs[0],
            Complex::new(102.0, 0.5),
            "direct = {direct}, external = {external}"
        );
    }
    Ok(())
}

#[test]
fn power_shadowed_even_with_a_constant_exponent() -> Result<()> {
    // `x^2` is rewritten to `square(x)` and `x^(1/3)` to `cbrt(x)`, unless `power` is the user's
    for direct in [false, true] {
        let mut d = Defuns::new();
        d.add_binary("power", my_binary);
        let mut t = Translator::new(config(false, direct, d));
        t.set_num_params(1);
        let two = t.append_constant(Complex::new(2.0, 0.0))?;
        t.append_powf(&Slot::Out(0), &Slot::Param(0), &Slot::Const(two), false)?;
        let app = t.compile()?;
        assert_eq!(real(&app, [5.0, 0.0]), 5002.0, "direct = {direct}");
    }
    Ok(())
}

#[test]
fn symbolica_text_calls_the_users_function() -> Result<()> {
    // `fun` is Symbolica's built-in function (prefixed `symbolica_` by the parser), and
    // `external_fun` a user function; both reach the user's `tan`, and a user function named
    // `symbolica_sin` is not taken for the built-in `sin`
    let text = "([\
        ('fun', ('out', 0), tan, [], [('param', 0)], False),\
        ('external_fun', ('out', 1), tan, [('param', 0)]),\
        ('external_fun', ('out', 2), symbolica_sin, [('param', 0)])\
        ], 0, [])";
    for direct in [false, true] {
        let mut d = Defuns::new();
        d.add_sliced_func::<f64>("tan", Box::new(Box::new(|a: &[f64]| 10.0 * a[0])))?;
        d.add_sliced_func::<f64>("symbolica_sin", Box::new(Box::new(|a: &[f64]| -a[0])))?;
        let app = Compiler::with_config(config(false, direct, d)).translate(text.to_string(), 1)?;
        let mut outs = [f64::NAN; 3];
        app.evaluate(&[0.5], &mut outs);
        assert_eq!(outs, [5.0, 5.0, -0.5], "direct = {direct}");
    }
    Ok(())
}

#[test]
fn operators_cannot_be_redefined() -> Result<()> {
    let mut d = Defuns::new();
    let refused = d.add_sliced_func::<f64>("abs", Box::new(Box::new(|a: &[f64]| a[0])));
    assert!(refused.is_err());
    for direct in [false, true] {
        let mut d = Defuns::new();
        d.add_unary("floor", my_unary);
        let result = call(config(false, direct, d), "floor", false, false);
        assert!(result.is_err(), "direct = {direct}");
    }
    Ok(())
}

#[test]
fn log_is_natural_through_the_composer() -> Result<()> {
    let x = 7.5f64;
    for direct in [false, true] {
        for external in [false, true] {
            for (name, want) in [("log", x.ln()), ("ln", x.ln()), ("log10", x.log10())] {
                let app = call(config(false, direct, Defuns::new()), name, false, external)?;
                let got = real(&app, [x, 0.0]);
                assert!(
                    (got - want).abs() < 1e-15,
                    "{name}, direct = {direct}: {got}"
                );

                let app = call(config(true, direct, Defuns::new()), name, false, external)?;
                let z = Complex::new(x, 0.75);
                let want = if name == "log10" { z.log10() } else { z.ln() };
                let mut outs = [Complex::new(f64::NAN, f64::NAN)];
                app.evaluate(&[z, Complex::new(0.0, 0.0)], &mut outs);
                assert!(
                    (outs[0] - want).norm() < 1e-15,
                    "complex {name}, direct = {direct}: {}",
                    outs[0]
                );
            }
        }
        // a user function named `log` is the user's
        let mut d = Defuns::new();
        d.add_unary("log", my_unary);
        assert_eq!(
            real(
                &call(config(false, direct, d), "log", false, false)?,
                [x, 0.0]
            ),
            107.5
        );
    }
    // Symbolica's text: `log` is natural
    let app = Compiler::with_config(config(false, false, Defuns::new())).translate(
        "([('fun', ('out', 0), log, [], [('param', 0)], False)], 0, [])".to_string(),
        1,
    )?;
    assert!((real(&app, [x, 0.0]) - x.ln()).abs() < 1e-15);
    Ok(())
}

#[test]
fn expr_log_is_decimal_and_log10_too() -> Result<()> {
    // a model's real `log` (SymPy's printer, CellML) stays the decimal logarithm
    let x = Expr::var("x");
    let mut config = base_config();
    config.set_symbolica(false);
    let mut app = Compiler::with_config(config).compile(
        std::slice::from_ref(&x),
        &[x.log10(), Expr::unary("log", &x), x.ln()],
    )?;
    let y = app.call(&[7.5]);
    assert_eq!(y, vec![7.5f64.log10(), 7.5f64.log10(), 7.5f64.ln()]);
    Ok(())
}
