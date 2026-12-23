//! `Application::load` of corrupt saved applications returns an error: no panic, and no abort on
//! a huge allocation (before this, of 600 corrupt files 60 panicked and 40 aborted). Version 5 files end with a checksum; the hardened loader (strict
//! MIR decoding, `Mir::validate`, `Config::check_loaded`) is tested on corrupt files whose checksum
//! is recomputed, and on version 4 files, which have none.
mod common;
use common::base_config;

use std::panic::{catch_unwind, AssertUnwindSafe};
use symjit::{Application, Compiler, Config, Storage};

const TEXT: &str = "([('fun', ('out', 0), sin, [], [('param', 0)], False), \
    ('add', ('out', 1), [('param', 0), ('const', 0)], 0), \
    ('if_else', ('param', 0), 1), \
    ('mul', ('temp', 0), [('param', 0), ('param', 0)], 0), \
    ('goto', 2), ('label', 1), \
    ('assign', ('temp', 1), ('const', 0)), \
    ('label', 2), \
    ('join', ('out', 2), ('param', 0), ('temp', 0), ('temp', 1))], 2, [1.5])";

fn config(complex: bool) -> Config {
    let mut c = base_config();
    c.set_complex(complex);
    c
}

fn saved(complex: bool) -> Vec<u8> {
    let app = Compiler::with_config(config(complex))
        .translate(TEXT.to_string(), 1)
        .unwrap();
    let mut bytes = Vec::new();
    app.save(&mut bytes).unwrap();
    bytes
}

fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in bytes {
        h ^= *b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

/// recomputes the checksum of a version 5 file (its last 8 bytes)
fn fix_checksum(bytes: &mut [u8]) {
    let n = bytes.len() - 8;
    let sum = fnv1a64(&bytes[..n]);
    bytes[n..].copy_from_slice(&sum.to_le_bytes());
}

/// the same file in version 4: no length, producer, extended options, calls or checksum
fn as_version_4(bytes: &[u8]) -> Vec<u8> {
    let body = &bytes[24..bytes.len() - 8];
    let producer = 1 + body[0] as usize;
    // the call table at the end: a count, then (name, kind) strings of one length byte each
    let calls = (0..body.len() - 8)
        .rev()
        .find(|&start| {
            let n = u64::from_le_bytes(body[start..start + 8].try_into().unwrap()) as usize;
            if n == 0 || n > 16 {
                return false;
            }
            let mut p = start + 8;
            for _ in 0..2 * n {
                if p >= body.len() {
                    return false;
                }
                p += 1 + body[p] as usize;
            }
            p == body.len()
        })
        .expect("the call table");
    let prog = &body[producer..calls];
    let mut v4 = Vec::new();
    v4.extend_from_slice(&bytes[..8]);
    v4.extend_from_slice(&4usize.to_le_bytes());
    v4.extend_from_slice(&prog[..48]);
    v4.extend_from_slice(&prog[56..]);
    v4
}

/// the number of corrupt files per test: 2000, or `$SYMJIT_LOAD_FUZZ`
fn cases() -> usize {
    std::env::var("SYMJIT_LOAD_FUZZ")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(2000)
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0 >> 11
    }

    /// one to three bytes of `bytes[from..to]` replaced
    fn corrupt(&mut self, bytes: &mut [u8], from: usize, to: usize) {
        for _ in 0..1 + self.next() % 3 {
            let pos = from + (self.next() as usize) % (to - from);
            bytes[pos] = self.next() as u8;
        }
    }
}

/// loads `bytes`: true if it loaded, false for an error; a panic fails the test
fn load(bytes: &[u8], complex: bool, what: &str) -> bool {
    match catch_unwind(AssertUnwindSafe(|| {
        Application::load(&mut &bytes[..], &config(complex))
    })) {
        Ok(r) => r.is_ok(),
        Err(e) => panic!(
            "{what}: load panicked: {}",
            e.downcast_ref::<String>()
                .cloned()
                .or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string()))
                .unwrap_or_default()
        ),
    }
}

#[test]
fn truncated_files_are_errors() {
    for complex in [false, true] {
        let bytes = saved(complex);
        for n in 0..bytes.len() {
            assert!(!load(&bytes[..n], complex, &format!("truncated at {n}")));
        }
        assert!(load(&bytes, complex, "whole"));
    }
}

#[test]
fn corruption_is_caught_by_the_checksum() {
    let mut rng = Rng(1);
    for complex in [false, true] {
        let bytes = saved(complex);
        for i in 0..500 {
            let mut b = bytes.clone();
            rng.corrupt(&mut b, 24, bytes.len());
            if b == bytes {
                continue;
            }
            let e = Application::load(&mut &b[..], &config(complex)).err();
            let e = e.map(|e| e.to_string()).unwrap_or_default();
            assert!(e.contains("checksum"), "{i}: {e}");
        }
    }
}

#[test]
fn corrupt_files_with_a_valid_checksum_do_not_panic_or_abort() {
    let mut rng = Rng(2);
    for complex in [false, true] {
        let bytes = saved(complex);
        let mut loaded = 0;
        for i in 0..cases() {
            let mut b = bytes.clone();
            rng.corrupt(&mut b, 24, bytes.len() - 8);
            fix_checksum(&mut b);
            loaded += load(&b, complex, &format!("case {i}")) as usize;
        }
        // a corrupt constant or option still loads: only structure is checked
        assert!(loaded < cases());
    }
}

#[test]
fn corrupt_version_4_files_do_not_panic_or_abort() {
    let mut rng = Rng(3);
    for complex in [false, true] {
        let bytes = saved(complex);
        let v4 = as_version_4(&bytes);
        assert!(load(&v4, complex, "version 4"));
        for i in 0..cases() {
            let mut b = v4.clone();
            rng.corrupt(&mut b, 16, v4.len());
            load(&b, complex, &format!("case {i}"));
        }
    }
}

/// replaces the `k`-th number of a JSON value (depth first) by `v`; returns false if there are
/// fewer numbers
fn set_number(value: &mut serde_json::Value, k: &mut usize, v: i64) -> bool {
    match value {
        serde_json::Value::Number(_) => {
            if *k == 0 {
                *value = serde_json::Value::from(v);
                return true;
            }
            *k -= 1;
            false
        }
        serde_json::Value::Array(a) => a.iter_mut().any(|x| set_number(x, k, v)),
        serde_json::Value::Object(o) => o.values_mut().any(|x| set_number(x, k, v)),
        _ => false,
    }
}

#[test]
fn corrupt_json_applications_do_not_panic_or_abort() {
    let mut rng = Rng(4);
    let values = [
        0i64,
        1,
        2,
        3,
        7,
        15,
        31,
        64,
        255,
        4096,
        1 << 20,
        1 << 40,
        -1,
    ];
    for complex in [false, true] {
        let app = Compiler::with_config(config(complex))
            .translate(TEXT.to_string(), 1)
            .unwrap();
        let json = app.save_json().unwrap();
        assert!(Application::load_json(&json, &config(complex), 0).is_ok());
        let mut count = 0usize;
        while set_number(&mut json.clone(), &mut count.clone(), 0) {
            count += 1;
        }
        for i in 0..cases() {
            let mut j = json.clone();
            let mut k = rng.next() as usize % count;
            set_number(&mut j, &mut k, values[rng.next() as usize % values.len()]);
            match catch_unwind(AssertUnwindSafe(|| {
                Application::load_json(&j, &config(complex), 0)
            })) {
                Ok(_) => {}
                Err(_) => panic!("JSON case {i}: load_json panicked"),
            }
        }
    }
}

/// A slot that is read but never written, in MIR the loader compacts (`promote`): an error, not
/// the compactor's panic (`cannot find Stack[..]`, found with `SYMJIT_LOAD_FUZZ=30000`).
#[test]
fn a_slot_read_but_never_written_is_an_error() {
    let mut c = config(false);
    c.set_promote(true);
    c.enable_simd512(true); // the wide MIR on x86-64 too (with AVX-512)
    let app = Compiler::with_config(c.clone())
        .translate(TEXT.to_string(), 1)
        .unwrap();
    let mut json = app.save_json().unwrap();
    assert!(Application::load_json(&json, &c, 0).is_ok());

    json["program"]["builder"]["count_stack"] = 501.into();
    let code = json["mir"]["code"].as_array_mut().unwrap();
    code.insert(
        0,
        serde_json::json!({"Load": {"dst": {"Gen": 0}, "loc": {"Stack": 500}}}),
    );
    code.insert(
        1,
        serde_json::json!({"Save": {"src": {"Gen": 0}, "loc": {"Mem": 0}}}),
    );
    match catch_unwind(AssertUnwindSafe(|| Application::load_json(&json, &c, 0))) {
        Ok(Ok(_)) => {
            // only the kernels' own MIRs are compacted on loading
            assert!(!c.wants_wide_mir());
        }
        Ok(Err(e)) => assert!(e.to_string().contains("never written"), "{e}"),
        Err(_) => panic!("load_json panicked"),
    }
}
