// Issue #47: the indirect translator (`direct = false`) builds expression trees, and
// `Block::trim_statements` passes the right-hand side of each assignment through `trim`, which
// (1) splits the tree so that it needs at most `count_scratch()` registers (its Ershov number) and
// (2) turns the calls in it into call statements. Some trees skipped `trim` and were refused:
// - the `_call_` pair of a two-argument by-register call (`powf`): each operand is trimmed to at
//   most `count_scratch()` registers, but not the pair: "the expression is too large";
// - the arguments of a call through memory (`Statement::LoadArgs`, e.g. a sliced user function) and
//   a branch condition (`Statement::BranchIf`, Symbolica's if/else): "the expression is too large"
//   for a long tree, and "unary operator Op("exp") is not recognized" for a call in them.
// The indirect translator folds a temporary read once into its reader, so a long sum (or a call)
// written to a temporary and passed to the call or branched on becomes that tree. A condition is
// such a tree when the slot `if_else` reads is read nowhere else: in Symbolica's usual form the
// `join` reads the same slot, which is then computed as an assignment (and was trimmed). The direct
// translator writes MIR as it goes, without these trees: every case here runs with both. Fixed by
// trimming those trees too (`trim_statements`, `break_call_binary`).
//
// A balanced sum of 2^k inputs needs k + 1 registers. The sizes come from `count_scratch()` (5 in
// complex mode at opt levels 0-2 and on x86-64 at opt level 3, 11 on aarch64 and riscv64 at opt
// level 3, 14 in real mode): 2^(s-1) inputs per `powf` operand (exactly s registers each, so that
// `trim` leaves them whole) and 2^s inputs for a call argument or a condition (s + 1).

mod common;
use common::base_config;

use anyhow::Result;
use num_complex::Complex;
use symjit::{Application, Composer, Config, Defuns, Slot, Translator};

#[derive(Clone, Copy, Debug)]
struct Options {
    direct: bool,
    complex: bool,
    fast_complex: bool,
    opt_level: u8,
}

// real (opt level 2) and complex with and without fast complex at opt levels 0, 2, 3
fn option_sets(direct: bool) -> Vec<Options> {
    let mut sets = vec![Options {
        direct,
        complex: false,
        fast_complex: false,
        opt_level: 2,
    }];
    for fast_complex in [false, true] {
        for opt_level in [0, 2, 3] {
            sets.push(Options {
                direct,
                complex: true,
                fast_complex,
                opt_level,
            });
        }
    }
    sets
}

fn config(o: Options, defuns: Option<Defuns>) -> Config {
    let mut config = base_config();
    config.set_direct(o.direct);
    config.set_complex(o.complex);
    config.set_fast_complex(o.fast_complex);
    config.set_opt_level(o.opt_level);
    if let Some(defuns) = defuns {
        config.set_defuns(defuns);
    }
    config
}

// `f(a, b) = 2 a + b`, through memory (a sliced function)
fn sliced_f(complex: bool) -> Result<Defuns> {
    let mut defuns = Defuns::new();
    if complex {
        defuns.add_sliced_func::<Complex<f64>>(
            "f",
            Box::new(Box::new(|a: &[Complex<f64>]| a[0] * 2.0 + a[1])),
        )?;
    } else {
        defuns.add_sliced_func::<f64>("f", Box::new(Box::new(|a: &[f64]| a[0] * 2.0 + a[1])))?;
    }
    Ok(defuns)
}

// inputs of moderate size (real in real mode)
fn inputs(n: usize, complex: bool) -> Vec<Complex<f64>> {
    (0..n)
        .map(|k| {
            let im = if complex {
                0.3 * (k % 7) as f64 / n as f64
            } else {
                0.0
            };
            Complex::new((k as f64 + 1.0) / n as f64, im)
        })
        .collect()
}

fn sum(p: &[Complex<f64>], range: std::ops::Range<usize>) -> Complex<f64> {
    p[range].iter().sum()
}

fn params(range: std::ops::Range<usize>) -> Vec<Slot> {
    range.map(Slot::Param).collect()
}

fn evaluate(app: &Application, p: &[Complex<f64>], complex: bool) -> Complex<f64> {
    if complex {
        app.evaluate_single(p)
    } else {
        let re: Vec<f64> = p.iter().map(|x| x.re).collect();
        Complex::new(app.evaluate_single(&re), 0.0)
    }
}

fn check(got: Complex<f64>, expected: Complex<f64>, what: String) {
    assert!(
        (got - expected).norm() <= 1e-11 * expected.norm().max(1.0),
        "{what}: {got} != {expected}"
    );
}

// a two-argument by-register call whose operands both need `count_scratch()` registers
fn powf_of_two_long_sums(direct: bool) -> Result<()> {
    for o in option_sets(direct) {
        let config = config(o, None);
        let m = 1usize << (config.count_scratch() - 1);
        let mut t = Translator::new(config);
        t.set_num_params(2 * m);
        t.append_add(&Slot::Temp(0), &params(0..m), 0)?;
        t.append_add(&Slot::Temp(1), &params(m..2 * m), 0)?;
        t.append_powf(&Slot::Out(0), &Slot::Temp(0), &Slot::Temp(1), !o.complex)?;
        let app = t.compile()?;

        // scaled so that the two sums are about 1 and 3 (the power stays finite)
        let p: Vec<Complex<f64>> = inputs(2 * m, o.complex)
            .iter()
            .map(|x| x * (4.0 / m as f64))
            .collect();
        let (a, b) = (sum(&p, 0..m), sum(&p, m..2 * m));
        let expected = if o.complex {
            a.powc(b)
        } else {
            Complex::new(a.re.powf(b.re), 0.0)
        };
        check(
            evaluate(&app, &p, o.complex),
            expected,
            format!("{o:?}, m {m}"),
        );
    }
    Ok(())
}

// a call through memory: a sliced function of two long sums
fn sliced_function_of_long_sums(direct: bool) -> Result<()> {
    for o in option_sets(direct) {
        let config = config(o, Some(sliced_f(o.complex)?));
        let n = 1usize << config.count_scratch();
        let mut t = Translator::new(config);
        t.set_num_params(2 * n);
        t.append_add(&Slot::Temp(0), &params(0..n), 0)?;
        t.append_add(&Slot::Temp(1), &params(n..2 * n), 0)?;
        t.append_fun(
            &Slot::Out(0),
            "f",
            &[Slot::Temp(0), Slot::Temp(1)],
            !o.complex,
        )?;
        let app = t.compile()?;

        let p = inputs(2 * n, o.complex);
        let expected = sum(&p, 0..n) * 2.0 + sum(&p, n..2 * n);
        check(
            evaluate(&app, &p, o.complex),
            expected,
            format!("{o:?}, n {n}"),
        );
    }
    Ok(())
}

// out = cond ? then : otherwise, in Symbolica's form: the branches write temporaries, which the
// `join` (a phi) merges. `if_else` branches on `cond`, the `join` reads the same condition from
// `join_cond`, so that `cond` is read once (and folded into the branch's condition).
fn if_else(
    t: &mut Translator,
    cond: Slot,
    join_cond: Slot,
    then: Slot,
    otherwise: Slot,
) -> Result<()> {
    t.append_if_else(&cond, 1)?;
    t.append_assign(&Slot::Temp(20), &then)?;
    t.append_goto(2)?;
    t.append_label(1)?;
    t.append_assign(&Slot::Temp(21), &otherwise)?;
    t.append_label(2)?;
    t.append_join(&Slot::Out(0), &join_cond, &Slot::Temp(20), &Slot::Temp(21))?;
    Ok(())
}

// a branch on a long sum, both ways
fn branch_on_a_long_sum(direct: bool) -> Result<()> {
    for o in option_sets(direct) {
        let n = 1usize << config(o, None).count_scratch();
        // the first n inputs are 1 (exact in any order of summation): the condition is n + shift
        for shift in [0.0, -(n as f64)] {
            let mut t = Translator::new(config(o, None));
            t.set_num_params(n + 2);
            let c = t.append_constant(Complex::new(shift, 0.0))?;
            let mut terms = params(0..n);
            terms.push(Slot::Const(c));
            t.append_add(&Slot::Temp(0), &terms, 0)?;
            t.append_add(&Slot::Temp(5), &terms, 0)?;
            if_else(
                &mut t,
                Slot::Temp(0),
                Slot::Temp(5),
                Slot::Param(n),
                Slot::Param(n + 1),
            )?;
            let app = t.compile()?;

            let mut p = inputs(n + 2, o.complex);
            p[0..n].fill(Complex::new(1.0, 0.0));
            let expected = if shift == 0.0 { p[n] } else { p[n + 1] };
            check(
                evaluate(&app, &p, o.complex),
                expected,
                format!("{o:?}, n {n}, shift {shift}"),
            );
        }
    }
    Ok(())
}

// a call in a call argument and in a condition: `f(exp(x), y)` and `if exp(x) - 1`
fn calls_in_call_arguments_and_conditions(direct: bool) -> Result<()> {
    for o in option_sets(direct) {
        let (x, y) = (Complex::new(0.5, 0.0), Complex::new(0.25, 0.0));

        let mut t = Translator::new(config(o, Some(sliced_f(o.complex)?)));
        t.set_num_params(2);
        t.append_fun(&Slot::Temp(0), "exp", &[Slot::Param(0)], !o.complex)?;
        t.append_fun(
            &Slot::Out(0),
            "f",
            &[Slot::Temp(0), Slot::Param(1)],
            !o.complex,
        )?;
        let app = t.compile()?;
        check(
            evaluate(&app, &[x, y], o.complex),
            x.exp() * 2.0 + y,
            format!("{o:?}: f(exp(x), y)"),
        );

        // exp(x) - 1 is 0 for x = 0 (then the else part), not 0 for x = 0.5
        for x in [x, Complex::new(0.0, 0.0)] {
            let mut t = Translator::new(config(o, None));
            t.set_num_params(2);
            let minus_one = t.append_constant(Complex::new(-1.0, 0.0))?;
            // the condition twice: for `if_else` (read once) and for the `join`
            for k in [0, 2] {
                t.append_fun(&Slot::Temp(k), "exp", &[Slot::Param(0)], !o.complex)?;
                t.append_add(
                    &Slot::Temp(k + 1),
                    &[Slot::Temp(k), Slot::Const(minus_one)],
                    0,
                )?;
            }
            if_else(
                &mut t,
                Slot::Temp(1),
                Slot::Temp(3),
                Slot::Param(1),
                Slot::Param(0),
            )?;
            let app = t.compile()?;
            let expected = if x.re != 0.0 { y } else { x };
            check(
                evaluate(&app, &[x, y], o.complex),
                expected,
                format!("{o:?}: if exp({x}) - 1"),
            );
        }
    }
    Ok(())
}

#[test]
fn powf_of_two_long_sums_direct() -> Result<()> {
    powf_of_two_long_sums(true)
}

#[test]
fn sliced_function_of_long_sums_direct() -> Result<()> {
    sliced_function_of_long_sums(true)
}

#[test]
fn branch_on_a_long_sum_direct() -> Result<()> {
    branch_on_a_long_sum(true)
}

#[test]
fn calls_in_call_arguments_and_conditions_direct() -> Result<()> {
    calls_in_call_arguments_and_conditions(true)
}

#[test]
fn powf_of_two_long_sums_indirect() -> Result<()> {
    powf_of_two_long_sums(false)
}

#[test]
fn sliced_function_of_long_sums_indirect() -> Result<()> {
    sliced_function_of_long_sums(false)
}

#[test]
fn branch_on_a_long_sum_indirect() -> Result<()> {
    branch_on_a_long_sum(false)
}

#[test]
fn calls_in_call_arguments_and_conditions_indirect() -> Result<()> {
    calls_in_call_arguments_and_conditions(false)
}
