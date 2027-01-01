//! The cases of a symjit-vs-SymbAnaFis benchmark (from the SymbAnaFis v0.9.1 benchmarks: kernels of
//! ODEs, a robot arm, a terrain gradient with `erf`, and small controls), checked against mpmath.
//! The data is in `tests/data/symbanafis` (see `make.py` there): for each case its parameters, its
//! expressions in Symbolica's notation, 67 rows of inputs and the outputs to 50 digits, rounded to
//! f64; and the programs as Symbolica saved them (`<case>.sjb`, symjit 2.31.1).
//!
//! Each case is compiled from its expressions (parsed here into `Expr`) and loaded from its saved
//! program, with the options that change the code (`opt_level`, `dag`, `inline_math`, AVX-512, ...),
//! and evaluated on an array of rows (the SIMD kernel and its tail) and row by row.
mod common;
use common::base_config;

use anyhow::{anyhow, bail, Result};
use serde_json::Value;
use symjit::{var, Application, Compiler, Config, Expr};

const DATA: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/symbanafis");

struct Case {
    name: String,
    params: Vec<String>,
    exprs: Vec<String>,
    rows: Vec<f64>,
    want: Vec<f64>,
}

fn cases() -> Result<Vec<Case>> {
    let text = std::fs::read_to_string(format!("{DATA}/cases.json"))?;
    let json: Value = serde_json::from_str(&text)?;
    let strings = |v: &Value| -> Vec<String> {
        v.as_array()
            .unwrap()
            .iter()
            .map(|s| s.as_str().unwrap().to_string())
            .collect()
    };
    let numbers = |v: &Value| -> Vec<f64> {
        v.as_array()
            .unwrap()
            .iter()
            .flat_map(|r| r.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()))
            .collect()
    };
    Ok(json
        .as_array()
        .ok_or_else(|| anyhow!("cases.json: not a list"))?
        .iter()
        .map(|c| Case {
            name: c["name"].as_str().unwrap().to_string(),
            params: strings(&c["params"]),
            exprs: strings(&c["exprs"]),
            rows: numbers(&c["rows"]),
            want: numbers(&c["want"]),
        })
        .collect())
}

/// A parser of the expressions: numbers, parameters, `pi`, `+ - * / ^`, unary minus and calls of
/// one argument, with the usual precedence (`^` binds tighter than unary minus and is right
/// associative).
struct Parser<'a> {
    text: &'a [u8],
    pos: usize,
    params: &'a [String],
}

impl Parser<'_> {
    fn parse(text: &str, params: &[String]) -> Result<Expr> {
        let mut p = Parser {
            text: text.as_bytes(),
            pos: 0,
            params,
        };
        let e = p.sum()?;
        p.skip();
        if p.pos != p.text.len() {
            bail!("{text}: unexpected text at {}", p.pos);
        }
        Ok(e)
    }

    fn skip(&mut self) {
        while self.pos < self.text.len() && self.text[self.pos] == b' ' {
            self.pos += 1;
        }
    }

    fn peek(&mut self) -> u8 {
        self.skip();
        self.text.get(self.pos).copied().unwrap_or(0)
    }

    fn expect(&mut self, c: u8) -> Result<()> {
        if self.peek() != c {
            bail!("expected '{}' at {}", c as char, self.pos);
        }
        self.pos += 1;
        Ok(())
    }

    fn sum(&mut self) -> Result<Expr> {
        let mut e = self.product()?;
        loop {
            match self.peek() {
                b'+' => {
                    self.pos += 1;
                    e = &e + &self.product()?;
                }
                b'-' => {
                    self.pos += 1;
                    e = &e - &self.product()?;
                }
                _ => return Ok(e),
            }
        }
    }

    fn product(&mut self) -> Result<Expr> {
        let mut e = self.unary()?;
        loop {
            match self.peek() {
                b'*' => {
                    self.pos += 1;
                    e = &e * &self.unary()?;
                }
                b'/' => {
                    self.pos += 1;
                    e = &e / &self.unary()?;
                }
                _ => return Ok(e),
            }
        }
    }

    fn unary(&mut self) -> Result<Expr> {
        if self.peek() == b'-' {
            self.pos += 1;
            return Ok(-&self.unary()?);
        }
        let base = self.atom()?;
        if self.peek() == b'^' {
            self.pos += 1;
            return Ok(base.pow(&self.unary()?));
        }
        Ok(base)
    }

    fn atom(&mut self) -> Result<Expr> {
        let c = self.peek();
        let start = self.pos;
        if c == b'(' {
            self.pos += 1;
            let e = self.sum()?;
            self.expect(b')')?;
            return Ok(e);
        }
        if c.is_ascii_digit() || c == b'.' {
            while self.pos < self.text.len()
                && (self.text[self.pos].is_ascii_digit() || b".eE".contains(&self.text[self.pos]))
            {
                self.pos += 1;
            }
            let s = std::str::from_utf8(&self.text[start..self.pos])?;
            return Ok(Expr::from(s.parse::<f64>()?));
        }
        while self.pos < self.text.len()
            && (self.text[self.pos].is_ascii_alphanumeric() || self.text[self.pos] == b'_')
        {
            self.pos += 1;
        }
        let name = std::str::from_utf8(&self.text[start..self.pos])?.to_string();
        if name.is_empty() {
            bail!("unexpected '{}' at {}", c as char, start);
        }
        if self.peek() == b'(' {
            self.pos += 1;
            let x = self.sum()?;
            self.expect(b')')?;
            return Ok(match name.as_str() {
                "sin" => x.sin(),
                "cos" => x.cos(),
                "tan" => x.tan(),
                "exp" => x.exp(),
                "log" => x.ln(),
                "sqrt" => x.sqrt(),
                "erf" => x.erf(),
                _ => bail!("unknown function {name}"),
            });
        }
        if name == "pi" {
            return Ok(Expr::from(std::f64::consts::PI));
        }
        if self.params.contains(&name) {
            return Ok(var(&name));
        }
        bail!("unknown symbol {name}")
    }
}

fn compile(case: &Case, c: &Config) -> Result<Application> {
    let outs = case
        .exprs
        .iter()
        .map(|s| Parser::parse(s, &case.params))
        .collect::<Result<Vec<_>>>()?;
    let vars: Vec<Expr> = case.params.iter().map(|p| var(p)).collect();
    Compiler::with_config(c.clone()).compile_params(&[], &outs, &vars)
}

fn load(case: &Case, c: &Config) -> Result<Application> {
    let mut file = std::fs::File::open(format!("{DATA}/{}.sjb", case.name))?;
    Application::load(&mut file, c)
}

/// an array of rows: the SIMD kernel (where there is one) and its tail
fn matrix(mut app: Application, case: &Case) -> Result<Vec<f64>> {
    let n = case.rows.len() / case.params.len();
    let mut outs = vec![0.0; n * app.count_obs];
    if app.config.is_bytecode() {
        app.evaluate_matrix(&case.rows, &mut outs, n);
    } else {
        app.prepare_simd();
        app.seal()?.evaluate_matrix(&case.rows, &mut outs, n);
    }
    Ok(outs)
}

/// row by row
fn single(app: Application, case: &Case) -> Result<Vec<f64>> {
    let count = app.count_obs;
    let app = app.seal()?;
    let mut outs = vec![0.0; case.want.len()];
    for (x, y) in case
        .rows
        .chunks(case.params.len())
        .zip(outs.chunks_mut(count))
    {
        app.evaluate(x, y);
    }
    Ok(outs)
}

/// Within a few units in the last place of the largest value of the output: the functions are
/// within 1 ulp, but the sums of the cases round and cancel (most in `pend`).
fn check(case: &Case, got: &[f64], tag: &str) {
    let count = case.exprs.len();
    assert_eq!(got.len(), case.want.len(), "{} {tag}", case.name);
    for j in 0..count {
        let scale = case.want[j..]
            .iter()
            .step_by(count)
            .fold(1.0f64, |m, w| m.max(w.abs()));
        for (i, (g, w)) in got[j..]
            .iter()
            .step_by(count)
            .zip(case.want[j..].iter().step_by(count))
            .enumerate()
        {
            assert!(
                (g - w).abs() <= 1e-14 * scale,
                "{} {tag}: row {i}, output {j}: {g:e}, not {w:e} ({:.1e} of {scale:e})",
                case.name,
                (g - w).abs() / scale
            );
        }
    }
}

type Variant = (&'static str, fn(&mut Config));

const VARIANTS: [Variant; 11] = [
    ("default", |_| {}),
    ("opt0", |c| c.set_opt_level(0)),
    ("opt3", |c| c.set_opt_level(3)),
    ("dag", |c| c.set_dag(true)),
    ("inline_math", |c| c.set_inline_math(true)),
    ("dag inline_math", |c| {
        c.set_dag(true);
        c.set_inline_math(true)
    }),
    ("inline_math_all", |c| c.set_inline_math_all(true)),
    ("simd512", |c| c.enable_simd512(true)),
    ("simd512 dag inline_math", |c| {
        c.enable_simd512(true);
        c.set_dag(true);
        c.set_inline_math(true)
    }),
    ("compress", |c| c.set_compress(true)),
    ("no fastmath", |c| c.set_fastmath(false)),
];

fn config(ty: &str) -> Config {
    let base = base_config();
    let mut c = Config::from_name(ty, base.opt).unwrap();
    c.set_stack_limit(base.stack_limit());
    c.set_simd(true);
    #[cfg(feature = "disasm")]
    c.set_verify(!c.is_bytecode());
    c
}

fn run(build: fn(&Case, &Config) -> Result<Application>, what: &str) -> Result<()> {
    let cases = cases()?;
    assert_eq!(cases.len(), 23);
    for case in &cases {
        for (name, variant) in VARIANTS {
            let mut c = config("native");
            variant(&mut c);
            let tag = format!("{what}, {name}");
            check(
                case,
                &matrix(build(case, &c)?, case)?,
                &format!("{tag}, matrix"),
            );
            check(
                case,
                &single(build(case, &c)?, case)?,
                &format!("{tag}, single"),
            );
        }
        let c = config("bytecode");
        check(
            case,
            &matrix(build(case, &c)?, case)?,
            &format!("{what}, bytecode"),
        );
    }
    Ok(())
}

#[test]
fn compiled_from_expressions() -> Result<()> {
    run(compile, "expressions")
}

#[test]
fn loaded_from_symbolica() -> Result<()> {
    run(load, "saved")
}
