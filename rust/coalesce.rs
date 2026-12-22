//! Copy coalescing and negation folding after `BridgeAllocator` (`promote`).
//!
//! The bridge turns stack traffic into register moves; this pass removes most of them, on
//! straight-line code with liveness checked (unlike `Mir::optimize_peephole`, which runs before
//! register allocation and assumes every temporary is used once):
//!
//! - copy propagation: after `r := s`, reads of `r` read `s` (until `r` or `s` is written);
//! - coalescing: `x := op(..); ..; d := x` becomes `d := op(..)` when `x` is dead after the move
//!   and `d` is neither read nor written in between; if `x` is read after the move (an
//!   accumulator saved to its own register and used on), those reads read `d` instead;
//! - negation folding, exact in IEEE arithmetic: with `t := -b`, `a + t` → `a - b`, `t + a` →
//!   `a - b`, `a - t` → `a + b`, `-t` → `b` (the sign of a NaN result may differ);
//! - dead register operations removed (`Mov`, `Bi`, `Uni`, loads into a register).
//!
//! Labels, branches, calls and argument transfers are barriers: no rewrite crosses them, and every
//! register is live at them, except at calls (they read their arguments only) and at the end of
//! the program (its results are in memory).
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
        // the same register as some Gen, Ret or Temp (`Reg::Raw`): its reads touch everything, so
        // no rewrite moves them or renames a register they alias into their place
        Reg::Raw(_) => ALL,
    }
}

/// what a function call may read (`live_out`): the special registers (%$, %t, %l, %r: its
/// arguments), and in complexified MIR the scratch `Gen(0..4)` (the generators' `call_complex`
/// takes a complex argument from `Gen(0)`, `Gen(1)`)
const CALL_READS: Mask = 0b1111 << 32;
const CALL_READS_COMPLEXIFIED: Mask = CALL_READS | 0b1111;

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
        Instruction::Select {
            dst,
            cond,
            true_val,
            false_val,
        } => (bit(cond) | bit(true_val) | bit(false_val), bit(dst)),
        Instruction::LoadMath { dst, s1, .. } | Instruction::LoadConstMath { dst, s1, .. } => {
            (bit(s1), bit(dst))
        }
        _ => (ALL, ALL),
    }
}

/// live registers after each instruction
fn live_out(code: &[Instruction], complexified: bool) -> Vec<Mask> {
    let call_reads = if complexified {
        CALL_READS_COMPLEXIFIED
    } else {
        CALL_READS
    };
    let mut out = vec![0; code.len()];
    // `code` is a whole program (`coalesce`): at its end (or its `End`), no register is live,
    // because its results are in memory (the epilogues, the fast kernels' included, read them from
    // there); a value left in a register there, such as a copy the bridge made of a promoted slot,
    // is dead
    let mut live = 0;
    for (i, q) in code.iter().enumerate().rev() {
        out[i] = live;
        live = if matches!(q, Instruction::End) {
            0
        } else if matches!(q, Instruction::Call { num_args, .. } if *num_args > 0) {
            // a function call reads its arguments (%l, %r; a complex call in complexified MIR
            // Gen(0), Gen(1)) and no other register: liveness flows through it (it stays a
            // barrier for the rewrites), so a copy left before it and read nowhere is dead
            live | call_reads
        } else if matches!(q, Instruction::Branch { label } if label == ".ret") {
            // a funclet's return (compress mode): only its result is read after it
            bit(&Reg::Ret)
        } else if barrier(q) {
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
        Instruction::Select {
            dst,
            cond,
            true_val,
            false_val,
        } => Instruction::Select {
            dst: *dst,
            cond: f(cond),
            true_val: f(true_val),
            false_val: f(false_val),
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
        | Instruction::Select { dst, .. }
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
        | Instruction::Select { dst, .. }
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

/// `x := op(..); ..; d := x` → `d := op(..)`, d untouched in between. If x is still read after
/// the move (the expression compiler's accumulator: a value built in `%0`, saved to its own
/// register and used on), those reads read `d` instead, up to x's next write or the end of its
/// live range, provided `d` keeps the value that long (not written while x is live).
fn coalesce_defs(
    code: &mut [Instruction],
    dead: &mut [bool],
    accumulators: bool,
    complexified: bool,
) -> bool {
    let live = live_out(code, complexified);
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
                if let Instruction::Mov { dst, s1 } = &code[j]
                    && *s1 == x
                        && *dst != x
                        && (is_gen(dst) || *dst == Reg::Ret)
                        && window & bit(dst) == 0
                    {
                        if live[j] & bit(&x) == 0 {
                            found = Some((j, *dst, Vec::new(), j));
                        } else if accumulators && is_gen(&x) && is_gen(dst)
                            && let Some((reads, end)) = later_reads(code, dead, &live, j, x, *dst) {
                                found = Some((j, *dst, reads, end));
                            }
                    }
                break;
            }
            window |= reads | writes;
        }
        match found {
            Some((j, d, reads, end)) => {
                code[i] = with_dst(&code[i], d);
                dead[j] = true;
                for k in reads {
                    code[k] = substitute(&code[k], x, d).unwrap();
                }
                changed = true;
                // the liveness of x and d changed up to `end`
                i = end + 1;
            }
            None => i += 1,
        }
    }
    changed
}

/// After the move `d := x` at `j`, with x still live: the instructions reading x up to its next
/// write or the end of its live range, and the last of them, if every one can read `d` instead
/// and `d` is not written while x is live (None otherwise). A barrier with x live fails (it reads
/// everything).
fn later_reads(
    code: &[Instruction],
    dead: &[bool],
    live: &[Mask],
    j: usize,
    x: Reg,
    d: Reg,
) -> Option<(Vec<usize>, usize)> {
    let mut reads = Vec::new();
    for k in j + 1..code.len() {
        if dead[k] {
            continue;
        }
        if barrier(&code[k]) {
            return None;
        }
        let (r, w) = uses(&code[k]);
        if r == ALL || w == ALL {
            return None; // untracked registers (Static, Gen >= 32): no conclusion about x or d
        }
        if r & bit(&x) != 0 {
            substitute(&code[k], x, d)?;
            reads.push(k);
        }
        let x_live = live[k] & bit(&x) != 0;
        if w & bit(&x) != 0 {
            return Some((reads, k)); // x redefined: its old value is no longer read
        }
        if w & bit(&d) != 0 {
            return if x_live { None } else { Some((reads, k)) };
        }
        if !x_live {
            return Some((reads, k));
        }
    }
    None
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
            && dst != s1 && is_gen(dst) && is_gen(s1) {
                negs.push((*dst, *s1));
            }
    }
    changed
}

/// removes pure operations whose result (a general register or %Ret) is never read: %Ret is read
/// explicitly only, or at a barrier (a call's result, the end), where everything is live
fn remove_dead(code: &mut [Instruction], dead: &mut [bool], complexified: bool) -> bool {
    let live = live_out(code, complexified);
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

/// Coalesces `code`, a whole program (straight-line or with branches; the bridge and the `dag`
/// allocator pass theirs, without loops), or in compress mode the main body or one funclet (the
/// bridge's `run_compressed`): its end is the program's, or a funclet's return.
/// `complexified`: complexified MIR, whose complex calls read `Gen(0)`, `Gen(1)`.
pub fn coalesce(mut code: Vec<Instruction>, complexified: bool) -> Vec<Instruction> {
    // the accumulator renaming only once the rest has converged: earlier, it can leave in-place
    // negations (`%0 := -%0`) that hide a double negation from `fold_negations`
    for accumulators in [false, true] {
        for _ in 0..8 {
            let mut changed = propagate(&mut code);
            changed |= fold_negations(&mut code);
            let mut dead = vec![false; code.len()];
            changed |= coalesce_defs(&mut code, &mut dead, accumulators, complexified);
            code = compact(code, &dead);
            let mut dead = vec![false; code.len()];
            changed |= remove_dead(&mut code, &mut dead, complexified);
            code = compact(code, &dead);
            if !changed {
                break;
            }
        }
    }
    code
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::symbol::Loc;

    fn text(code: &[Instruction]) -> Vec<String> {
        code.iter().map(|q| format!("{q:?}")).collect()
    }

    fn has(code: &[Instruction], q: &Instruction) -> bool {
        text(code).contains(&format!("{q:?}"))
    }

    fn g(k: u8) -> Reg {
        Reg::Gen(k)
    }

    fn bi(op: BinOp, dst: Reg, s1: Reg, s2: Reg) -> Instruction {
        Instruction::Bi { op, dst, s1, s2 }
    }

    fn save(src: Reg, k: u32) -> Instruction {
        Instruction::Save {
            src,
            loc: Loc::Mem(k),
        }
    }

    // `%0 := ..; %3 := %0; .. %0 read ..`: the accumulator's def writes %3 and its reads read %3
    #[test]
    fn accumulator_copy_coalesced() {
        let code = vec![
            bi(BinOp::Times, g(0), g(1), g(2)),
            Instruction::Mov { dst: g(3), s1: g(0) },
            bi(BinOp::Plus, g(4), g(0), g(5)),
            bi(BinOp::Times, g(0), g(4), g(4)), // %0 redefined
            save(g(0), 10),
            save(g(3), 11),
            save(g(4), 12),
            Instruction::End,
        ];
        let out = coalesce(code, false);
        assert_eq!(
            text(&out),
            text(&[
                bi(BinOp::Times, g(3), g(1), g(2)),
                bi(BinOp::Plus, g(4), g(3), g(5)),
                bi(BinOp::Times, g(0), g(4), g(4)),
                save(g(0), 10),
                save(g(3), 11),
                save(g(4), 12),
                Instruction::End,
            ])
        );
    }

    // %3 overwritten while %0 still holds the value: no renaming
    #[test]
    fn accumulator_copy_kept_when_target_overwritten() {
        let code = vec![
            bi(BinOp::Times, g(0), g(1), g(2)),
            Instruction::Mov { dst: g(3), s1: g(0) },
            save(g(3), 11),
            bi(BinOp::Plus, g(3), g(5), g(6)),
            bi(BinOp::Plus, g(4), g(0), g(3)),
            save(g(4), 12),
            Instruction::End,
        ];
        let out = coalesce(code, false);
        // %0's value must still reach the second Plus
        assert!(has(&out, &bi(BinOp::Plus, g(4), g(0), g(3))), "{out:?}");
        assert!(has(&out, &bi(BinOp::Times, g(0), g(1), g(2))), "{out:?}");
    }

    // a barrier while %0 is live: no renaming across it
    #[test]
    fn accumulator_copy_kept_across_barrier() {
        let code = vec![
            bi(BinOp::Times, g(0), g(1), g(2)),
            Instruction::Mov { dst: g(3), s1: g(0) },
            save(g(3), 11),
            Instruction::Label {
                label: "L".to_string(),
            },
            bi(BinOp::Plus, g(4), g(0), g(5)),
            save(g(4), 12),
            Instruction::End,
        ];
        let out = coalesce(code, false);
        assert!(has(&out, &bi(BinOp::Times, g(0), g(1), g(2))), "{out:?}");
        assert!(has(&out, &bi(BinOp::Plus, g(4), g(0), g(5))), "{out:?}");
    }
}
