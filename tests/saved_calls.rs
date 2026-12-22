//! Saved applications record the library that wrote them and the kind of every function they call
//! (sjb version 5, "symjit-application" format 2), and loading checks the calls against the
//! configuration's functions. Before, a program compiled for a sliced function (arguments in memory)
//! loaded with a plain one (arguments in registers), or the other way round, without an error and
//! computed wrong values: a native symjit save that calls Symbolica's functions, loaded by the
//! WebAssembly library, or a WebAssembly save loaded natively. A function that was not defined at
//! all panicked (`find_op(..).unwrap()` in `Mir::rerun`).
mod common;
use common::base_config;

use anyhow::Result;
use symjit::{Application, Composer, Config, Defuns, Slot, Storage, Translator};

extern "C" fn plain(x: f64, y: f64) -> f64 {
    x + y
}

fn sliced() -> Defuns {
    let mut d = Defuns::new();
    d.add_sliced_func::<f64>("f", Box::new(Box::new(|a: &[f64]| 10.0 * a[0] + a[1])))
        .unwrap();
    d
}

fn config_with(defuns: Option<Defuns>) -> Config {
    let mut config = base_config();
    config.set_complex(false);
    if let Some(d) = defuns {
        config.set_defuns(d);
    }
    config
}

/// out0 = name(p0, p1) + erf(p0), saved
fn saved(name: &str, defuns: Defuns) -> Result<Vec<u8>> {
    let mut t = Translator::new(config_with(Some(defuns)));
    t.set_num_params(2);
    t.append_fun(
        &Slot::Temp(0),
        name,
        &[Slot::Param(0), Slot::Param(1)],
        false,
    )?;
    t.append_fun(&Slot::Temp(1), "erf", &[Slot::Param(0)], false)?;
    t.append_add(&Slot::Out(0), &[Slot::Temp(0), Slot::Temp(1)], 0)?;
    let app = t.compile()?;
    let mut bytes = Vec::new();
    app.save(&mut bytes)?;
    Ok(bytes)
}

fn value(app: &Application) -> f64 {
    let mut outs = [f64::NAN];
    app.evaluate(&[0.5, 2.0], &mut outs);
    outs[0]
}

fn load_error(bytes: &[u8], defuns: Option<Defuns>) -> String {
    match Application::load(&mut &bytes[..], &config_with(defuns)) {
        Ok(_) => panic!("loaded"),
        Err(e) => e.to_string(),
    }
}

#[test]
fn the_file_names_its_producer() -> Result<()> {
    let bytes = saved("f", sliced())?;
    let (version, producer) = Application::sjb_producer(&mut &bytes[..])?;
    assert_eq!(version, 5);
    assert_eq!(producer, format!("symjit {}", env!("CARGO_PKG_VERSION")));
    assert_eq!(producer, Application::PRODUCER);
    Ok(())
}

#[test]
fn loads_with_the_same_functions() -> Result<()> {
    let bytes = saved("f", sliced())?;
    let app = Application::load(&mut &bytes[..], &config_with(Some(sliced())))?;
    assert_eq!(value(&app), 7.0 + libm_erf(0.5));
    Ok(())
}

#[test]
fn a_missing_function_is_an_error() -> Result<()> {
    let bytes = saved("f", sliced())?;
    let e = load_error(&bytes, None);
    assert!(e.contains("`f`") && e.contains("does not define"), "{e}");
    assert!(e.contains(Application::PRODUCER), "{e}");
    Ok(())
}

#[test]
fn a_function_of_another_kind_is_an_error() -> Result<()> {
    // compiled for a sliced function, loaded with a plain one (as the WebAssembly library defines
    // every user function), and the other way round
    let bytes = saved("f", sliced())?;
    let mut d = Defuns::new();
    d.add_binary("f", plain);
    let e = load_error(&bytes, Some(d));
    assert!(
        e.contains("`f` as a sliced function") && e.contains("as a binary function"),
        "{e}"
    );

    let mut d = Defuns::new();
    d.add_binary("f", plain);
    let bytes = saved("f", d)?;
    let e = load_error(&bytes, Some(sliced()));
    assert!(
        e.contains("`f` as a binary function") && e.contains("as a sliced function"),
        "{e}"
    );
    Ok(())
}

#[test]
fn a_user_function_cannot_replace_a_builtin_after_saving() -> Result<()> {
    // compiled with symjit's `erf`; a user `erf` when loading would change the values
    let bytes = saved("f", sliced())?;
    let mut d = sliced();
    d.add_sliced_func::<f64>("erf", Box::new(Box::new(|a: &[f64]| a[0])))?;
    let e = load_error(&bytes, Some(d));
    assert!(e.contains("symjit's function `erf`"), "{e}");
    Ok(())
}

#[test]
fn a_newer_version_is_refused() -> Result<()> {
    let mut bytes = saved("f", sliced())?;
    bytes[8..16].copy_from_slice(&(Application::SJB_VERSION + 1).to_le_bytes());
    let e = load_error(&bytes, Some(sliced()));
    assert!(e.contains("newer symjit"), "{e}");
    Ok(())
}

/// the same file in sjb version 4: no producer and no call table
fn as_version_4(bytes: &[u8]) -> Vec<u8> {
    // version 5: magic, version, the body's length, the body, the checksum
    let body = &bytes[24..bytes.len() - 8];
    let producer_len = 1 + body[0] as usize;
    let mut v4 = Vec::new();
    v4.extend_from_slice(&bytes[..8]);
    v4.extend_from_slice(&4usize.to_le_bytes());
    // the program, without the configuration's extended options (8 bytes after its magic number,
    // options, stack limit and argument count, behind the program's magic number)
    let prog = &body[producer_len..];
    v4.extend_from_slice(&prog[..48]);
    v4.extend_from_slice(&prog[56..]);
    // the call table, at the end: its count, then (name, kind) strings of one length byte each
    let mut end = v4.len();
    let mut table = 0;
    // find the count by trying each position from the end (names here are short)
    for start in (0..v4.len() - 8).rev() {
        let n = usize::from_le_bytes(v4[start..start + 8].try_into().unwrap());
        if n == 0 || n > 8 {
            continue;
        }
        let mut p = start + 8;
        let mut ok = true;
        for _ in 0..2 * n {
            if p >= v4.len() {
                ok = false;
                break;
            }
            p += 1 + v4[p] as usize;
        }
        if ok && p == v4.len() {
            table = v4.len() - start;
            break;
        }
    }
    assert!(table > 0);
    end -= table;
    v4.truncate(end);
    v4
}

#[test]
fn an_old_file_with_a_missing_function_is_an_error_not_a_panic() -> Result<()> {
    let v4 = as_version_4(&saved("f", sliced())?);
    let (version, producer) = Application::sjb_producer(&mut &v4[..])?;
    assert_eq!((version, producer.as_str()), (4, ""));
    // with the function: loads (unchecked kinds, as before)
    let app = Application::load(&mut &v4[..], &config_with(Some(sliced())))?;
    assert_eq!(value(&app), 7.0 + libm_erf(0.5));
    // without: an error
    let e = load_error(&v4, None);
    assert!(e.contains("`f`"), "{e}");
    Ok(())
}

#[test]
fn json_records_and_checks_the_calls() -> Result<()> {
    let bytes = saved("f", sliced())?;
    let app = Application::load(&mut &bytes[..], &config_with(Some(sliced())))?;
    let text = app.to_json()?;
    let value_json: serde_json::Value = serde_json::from_str(&text)?;
    assert_eq!(value_json["format_version"], 2);
    assert_eq!(value_json["producer"], Application::PRODUCER);
    assert_eq!(value_json["calls"]["f"], "sliced");
    assert_eq!(value_json["calls"]["erf"], "builtin");

    let back = Application::from_json(&text, &config_with(Some(sliced())))?;
    assert_eq!(value(&back), 7.0 + libm_erf(0.5));
    let e = match Application::from_json(&text, &config_with(None)) {
        Ok(_) => panic!("loaded"),
        Err(e) => e.to_string(),
    };
    assert!(e.contains("`f`"), "{e}");
    Ok(())
}

fn libm_erf(x: f64) -> f64 {
    // symjit's erf, through a program without user functions
    let mut t = Translator::new(config_with(None));
    t.set_num_params(1);
    t.append_fun(&Slot::Out(0), "erf", &[Slot::Param(0)], false)
        .unwrap();
    let app = t.compile().unwrap();
    let mut outs = [f64::NAN];
    app.evaluate(&[x], &mut outs);
    outs[0]
}
