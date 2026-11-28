// The indirect translator (`direct = false`) renames every write of a slot to a new variable (SSA)
// and reads a slot's latest write in program order; the values of an if/else are merged only by a
// `join` (a phi), as in Symbolica's evaluators. A slot written in both branches and read after them
// (or an output written so) took the else part's value on both paths, unwritten on the then path:
// the program compiled and its results were wrong (0, a stale value). The first pass now refuses
// such programs; the direct translator writes the slots themselves and computes them. Valid
// programs (Symbolica's if/else with a join, nested; an if without else; straight-line rewrites)
// compile as before.

mod common;
use common::base_config;

use anyhow::Result;
use symjit::{Application, Composer, Slot, Translator};

fn translator(direct: bool) -> Translator {
    let mut config = base_config();
    config.set_complex(false);
    config.set_direct(direct);
    let mut t = Translator::new(config);
    t.set_num_params(3);
    t
}

// out = p0 != 0 ? p1 : p2, with `dst` written in both branches (no join)
fn written_in_both_branches(t: &mut Translator, dst: Slot) -> Result<()> {
    t.append_if_else(&Slot::Param(0), 1)?;
    t.append_assign(&dst, &Slot::Param(1))?;
    t.append_goto(2)?;
    t.append_label(1)?;
    t.append_assign(&dst, &Slot::Param(2))?;
    t.append_label(2)?;
    Ok(())
}

fn values(app: &Application) -> (f64, f64) {
    (
        app.evaluate_single(&[1.0, 10.0, 20.0]),
        app.evaluate_single(&[0.0, 10.0, 20.0]),
    )
}

fn refused(t: &mut Translator) -> String {
    match t.compile() {
        Ok(_) => panic!("the indirect translator compiled a program that is not in SSA form"),
        Err(e) => e.to_string(),
    }
}

#[test]
fn an_output_written_in_both_branches() -> Result<()> {
    let mut t = translator(false);
    written_in_both_branches(&mut t, Slot::Out(0))?;
    let e = refused(&mut t);
    assert!(e.contains("Out(0) is last written in a branch"), "{e}");

    let mut t = translator(true);
    written_in_both_branches(&mut t, Slot::Out(0))?;
    assert_eq!(values(&t.compile()?), (10.0, 20.0));
    Ok(())
}

#[test]
fn a_temporary_written_in_both_branches_and_read_after_them() -> Result<()> {
    let build = |t: &mut Translator| -> Result<()> {
        written_in_both_branches(t, Slot::Temp(0))?;
        t.append_assign(&Slot::Out(0), &Slot::Temp(0))
    };
    // the read is refused when it is appended (the first pass runs as the program is built)
    let mut t = translator(false);
    let e = match build(&mut t) {
        Ok(()) => refused(&mut t),
        Err(e) => e.to_string(),
    };
    assert!(
        e.contains("Temp(0) is read after the branch that writes it"),
        "{e}"
    );

    let mut t = translator(true);
    build(&mut t)?;
    assert_eq!(values(&t.compile()?), (10.0, 20.0));
    Ok(())
}

// the valid forms, with both translators
#[test]
fn ssa_programs_still_compile() -> Result<()> {
    for direct in [false, true] {
        // Symbolica's if/else: temporaries merged by a join
        let mut t = translator(direct);
        t.append_if_else(&Slot::Param(0), 1)?;
        t.append_assign(&Slot::Temp(0), &Slot::Param(1))?;
        t.append_goto(2)?;
        t.append_label(1)?;
        t.append_assign(&Slot::Temp(1), &Slot::Param(2))?;
        t.append_label(2)?;
        t.append_join(
            &Slot::Out(0),
            &Slot::Param(0),
            &Slot::Temp(0),
            &Slot::Temp(1),
        )?;
        assert_eq!(values(&t.compile()?), (10.0, 20.0), "join, direct {direct}");

        // nested: the inner if/else in the outer else part, its join read by the outer join
        let mut t = translator(direct);
        t.append_if_else(&Slot::Param(0), 1)?;
        t.append_assign(&Slot::Temp(0), &Slot::Param(1))?;
        t.append_goto(2)?;
        t.append_label(1)?;
        t.append_if_else(&Slot::Param(1), 3)?;
        t.append_assign(&Slot::Temp(1), &Slot::Param(2))?;
        t.append_goto(4)?;
        t.append_label(3)?;
        t.append_assign(&Slot::Temp(2), &Slot::Param(1))?;
        t.append_label(4)?;
        t.append_join(
            &Slot::Temp(3),
            &Slot::Param(1),
            &Slot::Temp(1),
            &Slot::Temp(2),
        )?;
        t.append_label(2)?;
        t.append_join(
            &Slot::Out(0),
            &Slot::Param(0),
            &Slot::Temp(0),
            &Slot::Temp(3),
        )?;
        assert_eq!(
            values(&t.compile()?),
            (10.0, 20.0),
            "nested, direct {direct}"
        );

        // an if without else: the then part's value joined with the one before it
        let mut t = translator(direct);
        t.append_assign(&Slot::Temp(0), &Slot::Param(2))?;
        t.append_if_else(&Slot::Param(0), 1)?;
        t.append_assign(&Slot::Temp(1), &Slot::Param(1))?;
        t.append_label(1)?;
        t.append_join(
            &Slot::Out(0),
            &Slot::Param(0),
            &Slot::Temp(1),
            &Slot::Temp(0),
        )?;
        assert_eq!(
            values(&t.compile()?),
            (10.0, 20.0),
            "if without else, direct {direct}"
        );

        // straight-line rewrites, and a slot written in a branch and again after it
        let mut t = translator(direct);
        t.append_assign(&Slot::Out(0), &Slot::Param(2))?;
        t.append_assign(&Slot::Out(0), &Slot::Param(1))?;
        written_in_both_branches(&mut t, Slot::Temp(0))?;
        t.append_assign(&Slot::Temp(0), &Slot::Param(0))?;
        t.append_add(&Slot::Out(1), &[Slot::Temp(0), Slot::Out(0)], 0)?;
        let app = t.compile()?;
        let mut out = [0.0; 2];
        app.evaluate(&[1.0, 10.0, 20.0], &mut out);
        assert_eq!(out, [10.0, 11.0], "rewrites, direct {direct}");
    }
    Ok(())
}

// the same check in complex mode (the slots are pairs)
#[test]
fn complex_output_written_in_both_branches() -> Result<()> {
    let mut config = base_config();
    config.set_complex(true);
    config.set_direct(false);
    let mut t = Translator::new(config);
    t.set_num_params(3);
    written_in_both_branches(&mut t, Slot::Out(0))?;
    let e = refused(&mut t);
    assert!(e.contains("Out(0) is last written in a branch"), "{e}");
    Ok(())
}
