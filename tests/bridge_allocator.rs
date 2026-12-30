//! `BridgeAllocator` (`promote`, which opt_level 3 sets) moves stack slots into free registers. Register allocation must
//! not change a result: random programs with many shared subexpressions (stack slots), calls and
//! if/else blocks give the same bits at opt_level 2 and 3, real and complex, scalar and SIMD,
//! with and without `simd_branch`; and the code is the same from one compilation to the next.
//! The same for the `dag` allocator (`dag`), which takes the real straight-line programs.
mod common;

use anyhow::Result;
use common::base_config;
use num_complex::Complex;
use symjit::{Applet, Application, Composer, Config, Slot, Translator};

const PARAMS: usize = 4;
const ROWS: usize = 8;

struct Rng(u64);

impl Rng {
    fn below(&mut self, n: u64) -> u64 {
        // xorshift64
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 % n
    }
}

#[derive(Clone, Copy, Debug)]
enum Op {
    Add,
    Mul,
    Div,
    Sin,
    Exp,
    Sub,    // a + (-1) b: a negation, folded into a subtraction
    NegNeg, // (-1) ((-1) a)
}

/// A program as a list of steps over values (params 0..PARAMS, then the temporaries in order).
#[derive(Debug)]
enum Step {
    Calc(Op, usize, usize, usize), // op, a, b, constant
    // if p0 != 0 { then } else { other }, joined into a new value
    If(Box<Step>, Box<Step>),
    // an output written in the middle of the program, then read as a value (a written Mem slot)
    Out(usize),
}

struct Program {
    steps: Vec<Step>,
    outputs: Vec<usize>,
    mids: usize, // outputs written in the middle (Out(outputs.len()) ..)
}

fn random_step(rng: &mut Rng, n: usize, calls: bool) -> Step {
    // operands: mostly the recent values, sometimes any earlier one (long-lived shared values),
    // often an input itself (inputs read many times: promoted Param registers)
    let pick = |rng: &mut Rng| {
        let k = rng.below(12);
        if k < 3 {
            rng.below(PARAMS as u64) as usize
        } else if k < 6 {
            rng.below(n as u64) as usize
        } else {
            n - 1 - rng.below(n.min(6) as u64) as usize
        }
    };
    let (a, b) = (pick(rng), pick(rng));
    let op = match rng.below(if calls { 12 } else { 10 }) {
        0 | 1 => Op::Add,
        2..=4 => Op::Mul,
        5 => Op::Div,
        6 | 7 => Op::Sub,
        8 => Op::NegNeg,
        9 if calls => Op::Sin,
        9 => Op::Sub,
        _ => Op::Exp,
    };
    Step::Calc(op, a, b, rng.below(3) as usize)
}

fn random_program(seed: u64, len: usize, calls: bool, branches: bool) -> Program {
    let mut rng = Rng(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1);
    let mut steps = Vec::new();
    for i in 0..len {
        let n = PARAMS + i;
        if i > 0 && rng.below(10) == 0 {
            steps.push(Step::Out(PARAMS + rng.below(i as u64) as usize));
        } else if branches && rng.below(6) == 0 {
            let then = random_step(&mut rng, n, calls);
            let other = random_step(&mut rng, n, calls);
            steps.push(Step::If(Box::new(then), Box::new(other)));
        } else {
            steps.push(random_step(&mut rng, n, calls));
        }
    }
    let n = PARAMS + len;
    let mut outputs: Vec<usize> = (0..4)
        .map(|_| PARAMS + rng.below(len as u64) as usize)
        .collect();
    outputs.push(n - 1);
    let mids = steps.iter().filter(|s| matches!(s, Step::Out(_))).count();
    Program {
        steps,
        outputs,
        mids,
    }
}

struct Emitter {
    t: Translator,
    values: Vec<Slot>,
    next_out: usize,
    temps: usize,
    labels: usize,
    complex: bool,
    // if/else joined by writing one slot in both branches (the direct translator's Symbolica
    // gotos and composer if-blocks), not by `append_join`
    assign_join: bool,
}

impl Emitter {
    fn temp(&mut self) -> Slot {
        self.temps += 1;
        Slot::Temp(self.temps - 1)
    }

    fn calc(&mut self, step: &Step) -> Result<Slot> {
        let Step::Calc(op, a, b, c) = step else {
            unreachable!()
        };
        let (a, b, c) = (self.values[*a], self.values[*b], Slot::Const(*c));
        let complex = self.complex;
        let r = move |n: usize| if complex { 0 } else { n };
        let dst = self.temp();
        match op {
            Op::Add => self.t.append_add(&dst, &[a, b, c], r(3))?,
            Op::Mul => self.t.append_mul(&dst, &[a, b], r(2))?,
            Op::Div => {
                // a / (b * b + c): no division by zero
                let s = self.temp();
                self.t.append_mul(&s, &[b, b], r(2))?;
                let d = self.temp();
                self.t.append_add(&d, &[s, c], r(2))?;
                self.t
                    .append_div(&dst, &a, &d, !self.complex, !self.complex)?
            }
            Op::Sin => self.t.append_fun(&dst, "sin", &[a], false)?,
            Op::Sub => {
                let m = self.temp();
                self.t.append_mul(&m, &[Slot::Const(3), b], r(2))?;
                self.t.append_add(&dst, &[a, m], r(2))?
            }
            Op::NegNeg => {
                let m = self.temp();
                self.t.append_mul(&m, &[Slot::Const(3), a], r(2))?;
                self.t.append_mul(&dst, &[Slot::Const(3), m], r(2))?
            }
            Op::Exp => {
                // exp(sin(a)): bounded
                let s = self.temp();
                self.t.append_fun(&s, "sin", &[a], false)?;
                self.t.append_fun(&dst, "exp", &[s], false)?
            }
        }
        Ok(dst)
    }

    fn step(&mut self, step: &Step) -> Result<()> {
        let v = match step {
            Step::Calc(..) => self.calc(step)?,
            Step::Out(v) => {
                let o = Slot::Out(self.next_out);
                self.next_out += 1;
                let v = self.values[*v];
                self.t.append_assign(&o, &v)?;
                o
            }
            Step::If(then, other) if self.assign_join => {
                let (l_else, l_end) = (self.labels, self.labels + 1);
                self.labels += 2;
                let cond = Slot::Param(0);
                let j = self.temp();
                self.t.append_if_else(&cond, l_else)?;
                self.branch_assign(then, &j)?;
                self.t.append_goto(l_end)?;
                self.t.append_label(l_else)?;
                self.branch_assign(other, &j)?;
                self.t.append_label(l_end)?;
                j
            }
            Step::If(then, other) => {
                let (l_else, l_end) = (self.labels, self.labels + 1);
                self.labels += 2;
                let cond = Slot::Param(0);
                self.t.append_if_else(&cond, l_else)?;
                let x = self.calc(then)?;
                self.t.append_goto(l_end)?;
                self.t.append_label(l_else)?;
                let y = self.calc(other)?;
                self.t.append_label(l_end)?;
                let j = self.temp();
                self.t.append_join(&j, &cond, &x, &y)?;
                j
            }
        };
        self.values.push(v);
        Ok(())
    }

    /// One branch of an `assign_join` if/else: `j` is written, then more work follows in the
    /// branch (temporaries read only there, with earlier values), and `j` is written again
    fn branch_assign(&mut self, step: &Step, j: &Slot) -> Result<()> {
        let x = self.calc(step)?;
        self.t.append_assign(j, &x)?;
        let n = self.values.len();
        self.values.push(*j);
        for i in 0..6 {
            let last = self.values.len() - 1;
            let far = (n + 5 * i) % n;
            let op = if i % 2 == 0 { Op::Add } else { Op::Mul };
            let v = self.calc(&Step::Calc(op, last, far, i % 3))?;
            self.values.push(v);
        }
        let last = *self.values.last().unwrap();
        self.t.append_assign(j, &last)?;
        self.values.truncate(n);
        Ok(())
    }
}

fn compile(p: &Program, config: Config) -> Result<Application> {
    compile_with(p, config, false)
}

fn compile_with(p: &Program, config: Config, assign_join: bool) -> Result<Application> {
    let complex = config.is_complex();
    let mut t = Translator::new(config);
    t.set_num_params(PARAMS);
    for c in [0.5, 2.0, -1.25, -1.0] {
        t.append_constant(Complex::new(c, 0.0))?;
    }
    let mut e = Emitter {
        t,
        values: (0..PARAMS).map(Slot::Param).collect(),
        next_out: p.outputs.len(),
        temps: 0,
        labels: 0,
        complex,
        assign_join,
    };
    for s in &p.steps {
        e.step(s)?;
    }
    for (k, v) in p.outputs.iter().enumerate() {
        let v = e.values[*v];
        e.t.append_assign(&Slot::Out(k), &v)?;
    }
    let mut app = e.t.compile()?;
    app.prepare_simd();
    Ok(app)
}

/// the inputs: p0 is the condition (0 or 1, mixed across the rows), p1..p3 in [0.5, 1.5)
fn inputs(seed: u64) -> Vec<f64> {
    let mut rng = Rng(seed | 1);
    let mut x = Vec::new();
    for row in 0..ROWS {
        x.push((row + seed as usize).is_multiple_of(3) as u8 as f64);
        for _ in 1..PARAMS {
            x.push(0.5 + rng.below(1000) as f64 / 1000.0);
        }
    }
    x
}

/// the outputs as bits: SIMD over all rows, then the scalar kernel on row 0
fn run(app: &Applet, complex: bool, x: &[f64], outs: usize) -> Vec<u64> {
    let mut bits = Vec::new();
    if complex {
        // complex inputs: p0 stays real (the condition), the others get imaginary parts
        let xc: Vec<Complex<f64>> = x
            .iter()
            .enumerate()
            .map(|(i, v)| Complex::new(*v, if i % PARAMS == 0 { 0.0 } else { 0.25 - v / 3.0 }))
            .collect();
        let mut o = vec![Complex::new(f64::NAN, f64::NAN); ROWS * outs];
        app.evaluate_matrix(&xc, &mut o, ROWS);
        bits.extend(o.iter().flat_map(|z| [z.re.to_bits(), z.im.to_bits()]));
        let mut o = vec![Complex::new(f64::NAN, f64::NAN); outs];
        app.evaluate_matrix(&xc[..PARAMS], &mut o, 1);
        bits.extend(o.iter().flat_map(|z| [z.re.to_bits(), z.im.to_bits()]));
    } else {
        let mut o = vec![f64::NAN; ROWS * outs];
        app.evaluate_matrix(x, &mut o, ROWS);
        bits.extend(o.iter().map(|v| v.to_bits()));
        let mut o = vec![f64::NAN; outs];
        app.evaluate_matrix(&x[..PARAMS], &mut o, 1);
        bits.extend(o.iter().map(|v| v.to_bits()));
    }
    bits
}

fn config(opt_level: u8, complex: bool, simd_branch: bool, simd: bool) -> Config {
    config_direct(opt_level, complex, simd_branch, simd, false)
}

/// `direct`: the direct translator, which writes the outputs (Mem) as it goes and reads them back
fn config_direct(
    opt_level: u8,
    complex: bool,
    simd_branch: bool,
    simd: bool,
    direct: bool,
) -> Config {
    let mut c = base_config();
    c.set_direct(direct);
    c.set_opt_level(opt_level);
    c.set_complex(complex);
    c.set_simd_branch(simd_branch);
    c.set_simd(simd);
    c
}

fn check(len: usize, calls: bool, branches: bool, seeds: std::ops::Range<u64>) -> Result<()> {
    check_levels(len, calls, branches, seeds, (2, false), (3, false), false)
}

/// `promote` (opt_level 3 sets it) at each opt_level against the same opt_level without it
fn check_promote(
    len: usize,
    calls: bool,
    branches: bool,
    seeds: std::ops::Range<u64>,
) -> Result<()> {
    for opt in 0..=2 {
        check_levels(
            len,
            calls,
            branches,
            seeds.clone(),
            (opt, false),
            (opt, true),
            false,
        )?;
    }
    Ok(())
}

/// the same bits with the configurations of `want` and `got`: (opt_level, promote); `dag`: `got`
/// with the `dag` allocator
fn check_levels(
    len: usize,
    calls: bool,
    branches: bool,
    seeds: std::ops::Range<u64>,
    want_level: (u8, bool),
    got_level: (u8, bool),
    dag: bool,
) -> Result<()> {
    let level = |(opt, promote): (u8, bool), mut c: Config| {
        c.set_opt_level(opt);
        c.set_promote(promote);
        c
    };
    for seed in seeds {
        let p = random_program(seed, len, calls, branches);
        let x = inputs(seed);
        for complex in [false, true] {
            for simd_branch in [false, true] {
                if simd_branch && !branches {
                    continue;
                }
                for (simd, direct) in [(true, false), (false, false), (true, true), (false, true)] {
                    let what = format!(
                        "seed {seed}, len {len}, calls {calls}, branches {branches}, complex {complex}, simd_branch {simd_branch}, simd {simd}, direct {direct}"
                    );
                    let mut base = config_direct(2, complex, simd_branch, simd, direct);
                    // where `dag` takes the program, it fuses more than the peephole optimizer
                    // (which starts at opt_level 1; the direct translator is always at 2)
                    if dag && (direct || got_level.0 >= 1) && !calls && !branches {
                        base.set_fastmath(false);
                    }
                    let want = run(
                        &compile(&p, level(want_level, base.clone()))?.seal()?,
                        complex,
                        &x,
                        p.outputs.len() + p.mids,
                    );
                    let mut got_config = level(got_level, base);
                    got_config.set_dag(dag);
                    let got = run(
                        &compile(&p, got_config)?.seal()?,
                        complex,
                        &x,
                        p.outputs.len() + p.mids,
                    );
                    if got != want {
                        let f =
                            |b: &[u64]| b.iter().map(|u| f64::from_bits(*u)).collect::<Vec<_>>();
                        panic!(
                            "{what}, dag {dag}:\n {got_level:?} {:?}\n {want_level:?} {:?}\n{p:?}",
                            f(&got),
                            f(&want),
                            p = p.steps
                        );
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
fn straight_line_arithmetic() -> Result<()> {
    check(12, false, false, 0..40)?;
    check(80, false, false, 100..130)
}

#[test]
fn straight_line_with_calls() -> Result<()> {
    check(12, true, false, 200..240)?;
    check(80, true, false, 300..330)
}

#[test]
fn branches() -> Result<()> {
    check(12, false, true, 400..440)?;
    check(60, false, true, 500..530)
}

#[test]
fn branches_with_calls() -> Result<()> {
    check(12, true, true, 600..640)?;
    check(60, true, true, 700..730)
}

/// `promote` without opt_level 3: at opt_level 0 and 1 (no greedy allocator before it) it allocates
/// every temporary itself
#[test]
fn promote_at_every_opt_level() -> Result<()> {
    check_promote(12, false, false, 800..820)?;
    check_promote(60, true, false, 820..830)?;
    check_promote(40, true, true, 830..845)
}

/// the random programs do exercise the negation rules: their MIR at opt_level 2 has Neg
#[test]
fn programs_have_negations() -> Result<()> {
    let p = random_program(900, 40, false, false);
    let text = bytecode(&mut compile(&p, config(2, false, false, true))?, "neg");
    assert!(text.contains("Neg"), "{text}");
    Ok(())
}

/// the MIR after allocation, as `dump(.., "bytecode")` writes it (not the machine code: the order of
/// the function table, `Builder::ft`, is a HashSet's and changes the calls' displacements)
fn bytecode(app: &mut Application, tag: &str) -> String {
    // unique per call: the tests run in parallel
    static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!(
        "symjit-bridge-{}-{n}-{tag}.txt",
        std::process::id()
    ));
    let path = path.to_str().unwrap().to_string();
    assert!(app.dump(&path, "bytecode"));
    let text = std::fs::read_to_string(&path).unwrap();
    let _ = std::fs::remove_file(&path);
    text
}

/// the allocation does not depend on a HashMap's iteration order: the same MIR each time
#[test]
fn deterministic() -> Result<()> {
    for seed in 800..810 {
        let p = random_program(seed, 80, true, true);
        for complex in [false, true] {
            let first = bytecode(&mut compile(&p, config(3, complex, true, true))?, "first");
            for _ in 0..4 {
                let again = bytecode(&mut compile(&p, config(3, complex, true, true))?, "again");
                assert_eq!(again, first, "seed {seed}, complex {complex}");
            }
        }
    }
    Ok(())
}

/// the `dag` allocator (which implies `promote`) at each opt_level against the same opt_level
/// without promotion: straight-line programs it takes (real, without calls), and those it leaves
/// to the bridge allocator (calls, branches, complex)
#[test]
fn dag_allocator() -> Result<()> {
    for opt in 0..=2 {
        check_levels(
            12,
            false,
            false,
            1000..1030,
            (opt, false),
            (opt, false),
            true,
        )?;
        check_levels(
            80,
            false,
            false,
            1030..1040,
            (opt, false),
            (opt, false),
            true,
        )?;
    }
    check_levels(60, true, false, 1040..1050, (2, false), (2, false), true)?;
    check_levels(40, true, true, 1050..1060, (2, false), (2, false), true)
}

/// the MIR of `bytecode` without the configuration line (`dag` sets a bit in it)
fn mir_text(app: &mut Application, tag: &str) -> String {
    bytecode(app, tag)
        .lines()
        .filter(|l| !l.starts_with("config:"))
        .collect::<Vec<_>>()
        .join("\n")
}

/// the `dag` allocator takes the real straight-line programs (its MIR is not the bridge's) and
/// leaves the others to the bridge (the same MIR as `promote`'s)
#[test]
fn dag_allocator_takes_straight_line() -> Result<()> {
    let dag = |mut c: Config| {
        c.set_dag(true);
        c
    };
    for seed in 1100..1110 {
        let p = random_program(seed, 40, false, false);
        let c = config(3, false, false, true);
        let bridge = mir_text(&mut compile(&p, c.clone())?, "bridge");
        let ours = mir_text(&mut compile(&p, dag(c))?, "dag");
        assert_ne!(
            ours, bridge,
            "seed {seed}: the dag allocator did not take the program"
        );
        for (calls, branches, complex) in [
            (true, false, false),
            (false, true, false),
            (false, false, true),
        ] {
            let p = random_program(seed, 40, calls, branches);
            let c = config(3, complex, false, true);
            let bridge = mir_text(&mut compile(&p, c.clone())?, "bridge");
            let ours = mir_text(&mut compile(&p, dag(c))?, "dag");
            assert_eq!(
                ours, bridge,
                "seed {seed}, calls {calls}, branches {branches}, complex {complex}"
            );
        }
    }
    Ok(())
}

/// the `dag` allocator does not depend on a HashMap's iteration order either
#[test]
fn dag_allocator_deterministic() -> Result<()> {
    for seed in 1200..1210 {
        let p = random_program(seed, 80, false, false);
        let mut c = config(2, false, false, true);
        c.set_dag(true);
        let first = bytecode(&mut compile(&p, c.clone())?, "first");
        for _ in 0..4 {
            let again = bytecode(&mut compile(&p, c.clone())?, "again");
            assert_eq!(again, first, "seed {seed}");
        }
    }
    Ok(())
}

/// A `promote` application saved and loaded again: `from_parts` runs the bridge allocator on the
/// loaded MIR, which went through it already, so a register may hold an if/else join across the
/// branches, and the second pass must not give it to another slot in the then branch (its
/// liveness follows the jumps; `bridge::tests::join_register_live_across_else` pins that case).
#[test]
fn promote_save_load() -> Result<()> {
    for (len, seeds) in [(12, 900..960), (60, 960..990)] {
        for seed in seeds {
            let p = random_program(seed, len, seed % 2 == 0, true);
            let x = inputs(seed);
            let outs = p.outputs.len() + p.mids;
            for complex in [false, true] {
                // (direct, assign_join): only the direct translator writes a slot twice
                for (direct, assign_join) in [(false, false), (true, false), (true, true)] {
                    let base = config_direct(2, complex, false, true, direct);
                    let want = run(
                        &compile_with(&p, base.clone(), assign_join)?.seal()?,
                        complex,
                        &x,
                        outs,
                    );
                    let mut c = base;
                    c.set_opt_level(3);
                    c.set_promote(true);
                    let fresh = compile_with(&p, c.clone(), assign_join)?;
                    assert_eq!(
                        run(&fresh.seal()?, complex, &x, outs),
                        want,
                        "compiled: seed {seed}, len {len}, complex {complex}, direct {direct}, assign_join {assign_join}"
                    );
                    let app = compile_with(&p, c.clone(), assign_join)?;
                    let mut loaded = Application::from_json(&app.to_json()?, &c)?;
                    loaded.prepare_simd();
                    let got = run(&loaded.seal()?, complex, &x, outs);
                    assert_eq!(
                        got, want,
                        "loaded: seed {seed}, len {len}, complex {complex}, direct {direct}, assign_join {assign_join}"
                    );
                }
            }
        }
    }
    Ok(())
}
