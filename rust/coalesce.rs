//! Copy coalescing and negation folding after `BridgeAllocator` (opt_level 3).
//!
//! The bridge turns stack traffic into register moves; this pass removes most of them, on
//! straight-line code with liveness checked (unlike `Mir::optimize_peephole`, which runs before
//! register allocation and assumes every temporary is used once):
//!
//! - copy propagation: after `r := s`, reads of `r` read `s` (until `r` or `s` is written);
//! - coalescing: `x := op(..); ..; d := x` becomes `d := op(..)` when `x` is dead after the move
//!   and `d` is neither read nor written in between;
//! - negation folding, exact in IEEE arithmetic: with `t := -b`, `a + t` → `a - b`, `t + a` →
//!   `a - b`, `a - t` → `a + b`, `-t` → `b` (the sign of a NaN result may differ);
//! - dead register operations removed (`Mov`, `Bi`, `Uni`, loads into a register).
//!
//! Labels, branches, calls and argument transfers are barriers: every register is live there.
//! Results are unchanged, bit for bit (but for the sign of NaNs).

use crate::mir::{BinOp, Instruction, UniOp};
use crate::utils::Reg;

type Mask = u64;
const ALL: Mask = !0;

fn bit(r: &Reg) -> Mask {
    match r {
        Reg::Gen(k) if *k < 32 => 1 << k,
        Reg::Gen(_) => ALL, // not tracked: treated as everything
        Reg::Ret => 1 << 32,
        Reg::Temp => 1 << 33,
        Reg::Left => 1 << 34,
        Reg::Right => 1 << 35,
        Reg::Static(_) => ALL,
    }
}

fn is_gen(r: &Reg) -> bool {
    matches!(r, Reg::Gen(k) if *k < 32)
}

fn barrier(q: &Instruction) -> bool {
    matches!(
        q,
        Instruction::End
            | Instruction::Label { .. }
            | Instruction::Branch { .. }
            | Instruction::BranchIf { .. }
            | Instruction::Call { .. }
            | Instruction::LoadArgs { .. }
            | Instruction::SaveArgs { .. }
            | Instruction::LoadComplex { .. }
            | Instruction::SaveComplex { .. }
            | Instruction::ComplexBi { .. }
    )
}

/// (reads, writes) of a non-barrier instruction
fn uses(q: &Instruction) -> (Mask, Mask) {
    match q {
        Instruction::Nop => (0, 0),
        Instruction::Uni { dst, s1, .. } => (bit(s1), bit(dst)),
        Instruction::Bi { dst, s1, s2, .. } => (bit(s1) | bit(s2), bit(dst)),
        Instruction::Mov { dst, s1 } => (bit(s1), bit(dst)),
        Instruction::Load { dst, .. } | Instruction::LoadConst { dst, .. } => (0, bit(dst)),
        Instruction::Save { src, .. } => (bit(src), 0),
        Instruction::Fused { dst, a, b, c, .. } => (bit(a) | bit(b) | bit(c), bit(dst)),
        Instruction::IfElse {
            dst,
            true_val,
            false_val,
            ..
        } => (bit(true_val) | bit(false_val), bit(dst)),
        Instruction::LoadMath { dst, s1, .. } | Instruction::LoadConstMath { dst, s1, .. } => {
            (bit(s1), bit(dst))
        }
        _ => (ALL, ALL),
    }
}

/// live registers after each instruction
fn live_out(code: &[Instruction]) -> Vec<Mask> {
    let mut out = vec![0; code.len()];
    let mut live = ALL;
    for (i, q) in code.iter().enumerate().rev() {
        out[i] = live;
        live = if barrier(q) {
            ALL
        } else {
            let (r, w) = uses(q);
            (live & !w) | r
        };
    }
    out
}

/// `q` with its reads of `from` replaced by `to`; None if `q` is not one of the forms handled
fn substitute(q: &Instruction, from: Reg, to: Reg) -> Option<Instruction> {
    let f = |r: &Reg| if *r == from { to } else { *r };
    Some(match q {
        Instruction::Uni { op, dst, s1 } => Instruction::Uni {
            op: *op,
            dst: *dst,
            s1: f(s1),
        },
        Instruction::Bi { op, dst, s1, s2 } => Instruction::Bi {
            op: *op,
            dst: *dst,
            s1: f(s1),
            s2: f(s2),
        },
        Instruction::Mov { dst, s1 } => Instruction::Mov {
            dst: *dst,
            s1: f(s1),
        },
        Instruction::Save { src, loc } => Instruction::Save {
            src: f(src),
            loc: *loc,
        },
        Instruction::Fused { op, dst, a, b, c } => Instruction::Fused {
            op: *op,
            dst: *dst,
            a: f(a),
            b: f(b),
            c: f(c),
        },
        Instruction::IfElse {
            dst,
            true_val,
            false_val,
            cond,
        } => Instruction::IfElse {
            dst: *dst,
            true_val: f(true_val),
            false_val: f(false_val),
            cond: *cond,
        },
        Instruction::LoadMath { op, dst, s1, loc } => Instruction::LoadMath {
            op: *op,
            dst: *dst,
            s1: f(s1),
            loc: *loc,
        },
        Instruction::LoadConstMath { op, dst, s1, idx } => Instruction::LoadConstMath {
            op: *op,
            dst: *dst,
            s1: f(s1),
            idx: *idx,
        },
        _ => return None,
    })
}

/// the destination of a pure register operation (no effect but writing `dst`)
fn pure_dst(q: &Instruction) -> Option<Reg> {
    match q {
        Instruction::Uni { dst, .. }
        | Instruction::Bi { dst, .. }
        | Instruction::Mov { dst, .. }
        | Instruction::Load { dst, .. }
        | Instruction::LoadConst { dst, .. }
        | Instruction::LoadMath { dst, .. }
        | Instruction::LoadConstMath { dst, .. } => Some(*dst),
        _ => None,
    }
}

fn with_dst(q: &Instruction, d: Reg) -> Instruction {
    let mut q = q.clone();
    match &mut q {
        Instruction::Uni { dst, .. }
        | Instruction::Bi { dst, .. }
        | Instruction::Mov { dst, .. }
        | Instruction::Load { dst, .. }
        | Instruction::LoadConst { dst, .. }
        | Instruction::LoadMath { dst, .. }
        | Instruction::LoadConstMath { dst, .. } => *dst = d,
        _ => unreachable!(),
    }
    q
}

/// after `r := s` (s a general register), reads of `r` read `s`
fn propagate(code: &mut [Instruction]) -> bool {
    let mut changed = false;
    for i in 0..code.len() {
        let (r, s) = match &code[i] {
            Instruction::Mov { dst, s1 }
                if dst != s1 && is_gen(s1) && (is_gen(dst) || *dst == Reg::Ret) =>
            {
                (*dst, *s1)
            }
            _ => continue,
        };
        let stop = bit(&r) | bit(&s);
        for k in i + 1..code.len() {
            if barrier(&code[k]) {
                break;
            }
            let (reads, writes) = uses(&code[k]);
            if reads & bit(&r) != 0 {
                match substitute(&code[k], r, s) {
                    Some(q) => {
                        code[k] = q;
                        changed = true;
                    }
                    None => break,
                }
            }
            if writes & stop != 0 {
                break;
            }
        }
    }
    changed
}

/// `x := op(..); ..; d := x` → `d := op(..)`, x dead after the move, d untouched in between
fn coalesce_defs(code: &mut [Instruction], dead: &mut [bool]) -> bool {
    let live = live_out(code);
    let mut changed = false;
    let mut i = 0;
    while i < code.len() {
        let x = match pure_dst(&code[i]) {
            Some(x) if !dead[i] && (is_gen(&x) || x == Reg::Ret) => x,
            _ => {
                i += 1;
                continue;
            }
        };
        let mut window: Mask = 0; // registers read or written strictly between i and j
        let mut found = None;
        for j in i + 1..code.len() {
            if dead[j] {
                continue;
            }
            if barrier(&code[j]) {
                break;
            }
            let (reads, writes) = uses(&code[j]);
            if (reads | writes) & bit(&x) != 0 {
                if let Instruction::Mov { dst, s1 } = &code[j] {
                    if *s1 == x
                        && *dst != x
                        && (is_gen(dst) || *dst == Reg::Ret)
                        && window & bit(dst) == 0
                        && live[j] & bit(&x) == 0
                    {
                        found = Some((j, *dst));
                    }
                }
                break;
            }
            window |= reads | writes;
        }
        match found {
            Some((j, d)) => {
                code[i] = with_dst(&code[i], d);
                dead[j] = true;
                changed = true;
                i = j + 1;
            }
            None => i += 1,
        }
    }
    changed
}

/// with `t := -b`: `a + t` → `a - b`, `t + a` → `a - b`, `a - t` → `a + b`, `-t` → `b`
fn fold_negations(code: &mut [Instruction]) -> bool {
    let mut changed = false;
    let mut negs: Vec<(Reg, Reg)> = Vec::new(); // (t, b): t holds -b
    for k in 0..code.len() {
        if barrier(&code[k]) {
            negs.clear();
            continue;
        }
        let neg_of = |r: &Reg| negs.iter().find(|(t, _)| t == r).map(|(_, b)| *b);
        let new = match &code[k] {
            Instruction::Bi {
                op: BinOp::Plus,
                dst,
                s1,
                s2,
            } => {
                if let Some(b) = neg_of(s2) {
                    Some(Instruction::Bi {
                        op: BinOp::Minus,
                        dst: *dst,
                        s1: *s1,
                        s2: b,
                    })
                } else {
                    neg_of(s1).map(|b| Instruction::Bi {
                        op: BinOp::Minus,
                        dst: *dst,
                        s1: *s2,
                        s2: b,
                    })
                }
            }
            Instruction::Bi {
                op: BinOp::Minus,
                dst,
                s1,
                s2,
            } => neg_of(s2).map(|b| Instruction::Bi {
                op: BinOp::Plus,
                dst: *dst,
                s1: *s1,
                s2: b,
            }),
            Instruction::Uni {
                op: UniOp::Neg,
                dst,
                s1,
            } => neg_of(s1).map(|b| Instruction::Mov { dst: *dst, s1: b }),
            _ => None,
        };
        if let Some(q) = new {
            code[k] = q;
            changed = true;
        }
        let (_, writes) = uses(&code[k]);
        negs.retain(|(t, b)| writes & (bit(t) | bit(b)) == 0);
        if let Instruction::Uni {
            op: UniOp::Neg,
            dst,
            s1,
        } = &code[k]
        {
            if dst != s1 && is_gen(dst) && is_gen(s1) {
                negs.push((*dst, *s1));
            }
        }
    }
    changed
}

/// removes pure operations whose result (a general register or %Ret) is never read: %Ret is read
/// explicitly only, or at a barrier (a call's result, the end), where everything is live
fn remove_dead(code: &mut [Instruction], dead: &mut [bool]) -> bool {
    let live = live_out(code);
    let mut changed = false;
    for i in 0..code.len() {
        if dead[i] {
            continue;
        }
        if let Some(d) = pure_dst(&code[i]) {
            let self_move = matches!(&code[i], Instruction::Mov { dst, s1 } if dst == s1);
            if self_move || ((is_gen(&d) || d == Reg::Ret) && live[i] & bit(&d) == 0) {
                dead[i] = true;
                changed = true;
            }
        }
    }
    changed
}

fn compact(code: Vec<Instruction>, dead: &[bool]) -> Vec<Instruction> {
    code.into_iter()
        .zip(dead.iter())
        .filter(|(_, d)| !**d)
        .map(|(q, _)| q)
        .collect()
}

pub fn coalesce(mut code: Vec<Instruction>) -> Vec<Instruction> {
    for _ in 0..8 {
        let mut changed = propagate(&mut code);
        changed |= fold_negations(&mut code);
        let mut dead = vec![false; code.len()];
        changed |= coalesce_defs(&mut code, &mut dead);
        code = compact(code, &dead);
        let mut dead = vec![false; code.len()];
        changed |= remove_dead(&mut code, &mut dead);
        code = compact(code, &dead);
        if !changed {
            break;
        }
    }
    code
}

