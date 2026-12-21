#[macro_use]
mod macros;

use std::collections::HashMap;

use super::assembler::Assembler;
use super::code::Func;
use super::config::Config;
use super::symbol::Loc;
use super::utils::{Reg, EXPONENT, POW2I_MAGIC, TWO52, TWO52_1023};

const SP: u8 = 31;
const FP: u8 = 29;

const MEM: u8 = 19; // first arg = mem if direct mode, otherwise null
const PARAMS: u8 = 20; // fourth arg = params
const STATES: u8 = 21; // second arg = states+obs if indirect mode, otherwise null
const IDX: u8 = 22; // third arg = index if indirect mode
const CALL: u8 = 23; // call pointer
const STACK: u8 = 24;
const CONSTS: u8 = 25; // the constant pool (`@consts`), set by the prologues: one load per constant
const ARGS: u8 = 26; // `@args`, the `_ultra` calls' slot tables (`ArgTables`): set in compressed ultra programs

const SCRATCH1: u8 = 9;
const SCRATCH2: u8 = 10;
const SCRATCH3: u8 = 11;
const COUNTER: u8 = 12;
const TEMP: u8 = ϕ(Reg::Temp);

const LR: u8 = 30;
const LR2: u8 = 15;

/*
 * registers v8 to v15 are ABI-preserved
 * registers v29-v31 can be temporary
 */
const FMAP: [u8; 32] = [
    2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 8, 9, 10, 11, 12, 13, 14,
    15, 29, 30, 31, 0, 1,
];

const T0: u8 = 29;
const T1: u8 = 30;
const T2: u8 = 31;

mod complex;
pub mod downgrade;
mod scalar;
mod vector;

#[cfg(test)]
mod tests;

pub use complex::ArmComplexGenerator;
pub use scalar::ArmGenerator;
pub use vector::ArmSimdGenerator;

const fn ϕ(r: Reg) -> u8 {
    match r {
        Reg::Ret => 0,  // d0
        Reg::Temp => 1, // d1
        Reg::Left => 0,
        Reg::Right => 1,
        Reg::Gen(dst) => FMAP[dst as usize],
        Reg::Static(..) => panic!("passing static registers to codegen"),
    }
}

fn emit(a: &mut Assembler, w: u32) {
    a.append_word(w);
}

// The exponent-field operations (`utils::pow2i`, `getexp`, `getmant`) on the low lane (`d`
// registers; the high lane becomes zero, as the complex generator needs) or on both lanes
// (`vector`). They use x(SCRATCH1) and T2.

/// T2 := `bits` (in every lane if `vector`)
fn load_bits(a: &mut Assembler, bits: u64, vector: bool) {
    emit(a, arm! {movz x(SCRATCH1), #(bits & 0xffff) as u32});
    if (bits >> 16) & 0xffff != 0 {
        emit(a, arm! {movk_lsl16 x(SCRATCH1), #((bits >> 16) & 0xffff) as u32});
    }
    if (bits >> 32) & 0xffff != 0 {
        emit(a, arm! {movk_lsl32 x(SCRATCH1), #((bits >> 32) & 0xffff) as u32});
    }
    if (bits >> 48) != 0 {
        emit(a, arm! {movk_lsl48 x(SCRATCH1), #(bits >> 48) as u32});
    }
    emit(a, arm! {fmov d(T2), x(SCRATCH1)});
    if vector {
        emit(a, arm! {dup q(T2), q(T2)[0]});
    }
}

fn emit_pow2i(a: &mut Assembler, dst: u8, s1: u8, vector: bool) {
    load_bits(a, POW2I_MAGIC, vector);
    if vector {
        emit(a, arm! {fadd q(dst), q(s1), q(T2)});
        emit(a, arm! {shl q(dst), q(dst), #52});
    } else {
        emit(a, arm! {fadd d(dst), d(s1), d(T2)});
        emit(a, arm! {shl d(dst), d(dst), #52});
    }
}

fn emit_getexp(a: &mut Assembler, dst: u8, s1: u8, vector: bool) {
    if vector {
        emit(a, arm! {fabs q(dst), q(s1)});
        emit(a, arm! {ushr q(dst), q(dst), #52});
        load_bits(a, TWO52, true);
        emit(a, arm! {orr v(dst).16b, v(dst).16b, v(T2).16b});
        load_bits(a, TWO52_1023, true);
        emit(a, arm! {fsub q(dst), q(dst), q(T2)});
    } else {
        emit(a, arm! {fabs d(dst), d(s1)});
        emit(a, arm! {ushr d(dst), d(dst), #52});
        load_bits(a, TWO52, false);
        emit(a, arm! {orr v(dst).8b, v(dst).8b, v(T2).8b});
        load_bits(a, TWO52_1023, false);
        emit(a, arm! {fsub d(dst), d(dst), d(T2)});
    }
}

fn emit_getmant(a: &mut Assembler, dst: u8, s1: u8, vector: bool) {
    load_bits(a, EXPONENT, vector);
    if vector {
        emit(a, arm! {bic v(dst).16b, v(s1).16b, v(T2).16b});
        emit(a, arm! {fmov q(T2), #1.0});
        emit(a, arm! {orr v(dst).16b, v(dst).16b, v(T2).16b});
    } else {
        emit(a, arm! {bic v(dst).8b, v(s1).8b, v(T2).8b});
        emit(a, arm! {fmov d(T2), #1.0});
        emit(a, arm! {orr v(dst).8b, v(dst).8b, v(T2).8b});
    }
}

fn save_nonvolatile_regs(a: &mut Assembler, config: &Config) {
    a.set_label("@self");
    emit(a, arm! {sub sp, sp, #80});
    emit(a, arm! {stp lr, x(FP), [sp, #0]});
    emit(a, arm! {stp x(MEM), x(STATES), [sp, #16]});
    emit(a, arm! {stp x(IDX), x(PARAMS), [sp, #32]});
    emit(a, arm! {stp x(CALL), x(STACK), [sp, #48]});
    emit(a, arm! {stp x(CONSTS), x(CONSTS + 1), [sp, #64]});
    set_const_base(a);
    set_args_base(a, config);

    emit(a, arm! {mov x(FP), sp});

    emit(a, arm! {mov x(MEM), x(0)});
    emit(a, arm! {mov x(STATES), x(1)});
    emit(a, arm! {mov x(IDX), x(2)});
    emit(a, arm! {mov x(PARAMS), x(3)});
}

fn load_nonvolatile_regs(a: &mut Assembler) {
    emit(a, arm! {mov sp, x(FP)});

    emit(a, arm! {ldp lr, x(FP), [sp, #0]});
    emit(a, arm! {ldp x(MEM), x(STATES), [sp, #16]});
    emit(a, arm! {ldp x(IDX), x(PARAMS), [sp, #32]});
    emit(a, arm! {ldp x(CALL), x(STACK), [sp, #48]});
    emit(a, arm! {ldp x(CONSTS), x(CONSTS + 1), [sp, #64]});
    emit(a, arm! {add sp, sp, #80});
}

/// `x(CONSTS)` := the address of the constant pool (`@consts`, after `@data`): a constant is then one
/// load (`ldr d` of an 8-byte entry, `ldr q` of a 16-byte one) instead of adrp + add + load.
fn set_const_base(a: &mut Assembler) {
    a.jump_abs("@consts", (a.ip() & 0xfffff000) as u32, |offset, pg| {
        arm! {adrp x(CONSTS), label((offset - pg as i32) as u32)}
    });
    a.jump_abs(
        "@consts",
        0,
        |offset, _| arm! {add x(CONSTS), x(CONSTS), #offset & 0x0fff},
    );
}

/// `x(ARGS)` := the address of `@args` (`ArgTables`), in the kernels of compressed programs that
/// may call `_ultra` funclets (x26 is saved with x25 by every prologue).
fn set_args_base(a: &mut Assembler, config: &Config) {
    if !(config.compress() && config.ultra()) {
        return;
    }
    a.jump_abs("@args", (a.ip() & 0xfffff000) as u32, |offset, pg| {
        arm! {adrp x(ARGS), label((offset - pg as i32) as u32)}
    });
    a.jump_abs(
        "@args",
        0,
        |offset, _| arm! {add x(ARGS), x(ARGS), #offset & 0x0fff},
    );
}

/// The slot tables of a compressed program's `_ultra` funclet calls, at `@args` after the constant
/// pool. A call passes its table's position (in 8-byte units from `@args`, `x(ARGS)`) in x0, one
/// `movz` (a `movk` too past 512 KB), instead of packing the slot numbers into x0-x7 itself (a
/// `movz`/`movk` per argument); the funclet's `_ultra` entry loads the table into x0, x1, ... (`ldp`)
/// and unpacks them as before. A table is the 16-bit slot numbers of a call's arguments packed as
/// the registers were (four to an 8-byte word, the first in the low bits), padded to 8 bytes; calls
/// with the same arguments share one.
#[derive(Default)]
pub struct ArgTables {
    data: Vec<u16>,
    index: HashMap<Vec<u16>, usize>,
}

impl ArgTables {
    /// x0 := the position of the table of `locs` (all stack slots below 65536: `Statement` passes
    /// only those to `_ultra` funclets)
    fn load(&mut self, a: &mut Assembler, locs: &[Loc]) {
        let slots: Vec<u16> = locs
            .iter()
            .map(|loc| match loc {
                Loc::Stack(idx) if *idx < 65536 => *idx as u16,
                _ => panic!("an argument of an _ultra call is not a stack slot below 65536: {loc:?}"),
            })
            .collect();

        let k = match self.index.get(&slots) {
            Some(k) => *k,
            None => {
                let k = self.data.len() / 4;
                self.data.extend(&slots);
                self.data.resize(self.data.len().next_multiple_of(4), 0);
                self.index.insert(slots, k);
                k
            }
        };

        assert!(k < 1 << 32);
        emit(a, arm! {movz x(0), #k & 0xffff});
        if k >> 16 != 0 {
            emit(a, arm! {movk_lsl16 x(0), #k >> 16});
        }
    }

    /// `@args` and the tables (8-byte words: `downgrade_f32` converts the data before `@args` only)
    fn append(&mut self, a: &mut Assembler) {
        assert!(a.ip() & 7 == 0);
        a.set_label("@args");
        for w in std::mem::take(&mut self.data).chunks(4) {
            let q = w
                .iter()
                .enumerate()
                .fold(0u64, |q, (i, s)| q | ((*s as u64) << (16 * i)));
            a.append_quad(q);
        }
        self.index.clear();
    }
}

fn allocate_stack(a: &mut Assembler, size: u32, _with_arena: bool) {
    sub_stack(a, size);
    emit(a, arm! {mov x(STACK), sp});
}

fn call_funclet(a: &mut Assembler, label: &str) {
    if label == "@complex_root" {
        emit(a, arm! {mov x(LR2), x(LR)});
        a.jump(label, 0, |offset, _| arm! {bl label(offset)});
        emit(a, arm! {mov x(LR), x(LR2)});
        return;
    }

    // bl puts the return address in the link register: a subroutine that calls another one (a
    // model kernel's own funclets inside pacrunner's subroutines) would lose its own and its `ret`
    // would return into itself, so the link register is saved on the stack around every call
    // (x86-64's call pushes it). The kernels address their slots through x(STACK), not sp.
    emit(a, arm! {sub sp, sp, #16});
    emit(a, arm! {stp lr, x(LR2), [sp, #0]});
    a.jump(label, 0, |offset, _| arm! {bl label(offset)});
    emit(a, arm! {ldp lr, x(LR2), [sp, #0]});
    emit(a, arm! {add sp, sp, #16});
}

fn load_long(a: &mut Assembler, reg: u8, label: &str) {
    let data = (a.ip() & 0xfffff000) as u32 | reg as u32;

    a.jump_abs(label, data, |offset, data| {
        let pg = (data & 0xfffff000) as i32;
        let reg = (data & 0xff) as u8;
        arm! {adrp x(reg), label((offset - pg) as u32)}
    });

    a.jump_abs(
        label,
        reg as u32,
        |offset, reg| arm! {ldr x(reg), [x(reg), #offset & 0x0fff]},
    );
}

fn load_d_from_mem(a: &mut Assembler, d: u8, base: u8, idx: u32) {
    if idx < 4096 {
        emit(a, arm! {ldr d(d), [x(base), #8*idx]});
    } else if idx < 65536 {
        emit(a, arm! {movz x(SCRATCH1), #idx});
        emit(a, arm! {ldr d(d), [x(base), x(SCRATCH1), lsl #3]});
    } else {
        emit(a, arm! {movz x(SCRATCH1), #idx & 0xffff});
        emit(a, arm! {movk_lsl16 x(SCRATCH1), #idx >> 16});
        emit(a, arm! {ldr d(d), [x(base), x(SCRATCH1), lsl #3]});
    }
}

fn save_d_to_mem(a: &mut Assembler, d: u8, base: u8, idx: u32) {
    if idx < 4096 {
        emit(a, arm! {str d(d), [x(base), #8*idx]});
    } else if idx < 65536 {
        emit(a, arm! {movz x(SCRATCH1), #idx});
        emit(a, arm! {str d(d), [x(base), x(SCRATCH1), lsl #3]});
    } else {
        emit(a, arm! {movz x(SCRATCH1), #idx & 0xffff});
        emit(a, arm! {movk_lsl16 x(SCRATCH1), #idx >> 16});
        emit(a, arm! {str d(d), [x(base), x(SCRATCH1), lsl #3]});
    }
}

fn load_paired_d_from_mem(a: &mut Assembler, d1: u8, d2: u8, base: u8, idx: u32) {
    // the pair forms below address the pair `idx / 2` (e.g. `idx >> 1`, scaled by the pair's
    // size), so they need an even slot; an odd one (only in a corrupt or hand-made MIR) takes two
    // single instructions
    if idx & 1 != 0 {
        load_d_from_mem(a, d1, base, idx);
        load_d_from_mem(a, d2, base, idx + 1);
        return;
    }

    match idx {
        0..64 => emit(a, arm! {ldp d(d1), d(d2), [x(base), #8*idx]}),
        64..256 => {
            emit(a, arm! {add x(SCRATCH1), x(base), #8*idx});
            emit(a, arm! {ldp d(d1), d(d2), [x(SCRATCH1), #0]});
        }
        256..4096 => {
            emit(a, arm! {ldr d(d1), [x(base), #8*idx]});
            emit(a, arm! {ldr d(d2), [x(base), #8*(idx+1)]});
        }
        4096..65536 => {
            emit(a, arm! {movz x(SCRATCH1), #idx});
            emit(a, arm! {add x(SCRATCH1), x(base), x(SCRATCH1), lsl #3});
            emit(a, arm! {ldp d(d1), d(d2), [x(SCRATCH1), #0]});
        }
        65536..131072 => {
            emit(a, arm! {movz x(SCRATCH1), #idx >> 1});
            emit(a, arm! {add x(SCRATCH1), x(base), x(SCRATCH1), lsl #4});
            emit(a, arm! {ldp d(d1), d(d2), [x(SCRATCH1), #0]});
        }
        idx => {
            emit(a, arm! {movz x(SCRATCH1), #idx & 0xffff});
            emit(a, arm! {movk_lsl16 x(SCRATCH1), #idx >> 16});
            emit(a, arm! {add x(SCRATCH1), x(base), x(SCRATCH1), lsl #3});
            emit(a, arm! {ldp d(d1), d(d2), [x(SCRATCH1), #0]});
        }
    }
}

fn save_paired_d_to_mem(a: &mut Assembler, d1: u8, d2: u8, base: u8, idx: u32) {
    // the pair forms below address the pair `idx / 2` (e.g. `idx >> 1`, scaled by the pair's
    // size), so they need an even slot; an odd one (only in a corrupt or hand-made MIR) takes two
    // single instructions
    if idx & 1 != 0 {
        save_d_to_mem(a, d1, base, idx);
        save_d_to_mem(a, d2, base, idx + 1);
        return;
    }

    match idx {
        0..64 => emit(a, arm! {stp d(d1), d(d2), [x(base), #8*idx]}),
        64..256 => {
            emit(a, arm! {add x(SCRATCH1), x(base), #8*idx});
            emit(a, arm! {stp d(d1), d(d2), [x(SCRATCH1), #0]});
        }
        256..4096 => {
            emit(a, arm! {str d(d1), [x(base), #8*idx]});
            emit(a, arm! {str d(d2), [x(base), #8*(idx+1)]});
        }
        4096..65536 => {
            emit(a, arm! {movz x(SCRATCH1), #idx});
            emit(a, arm! {add x(SCRATCH1), x(base), x(SCRATCH1), lsl #3});
            emit(a, arm! {stp d(d1), d(d2), [x(SCRATCH1), #0]});
        }
        65536..131072 => {
            emit(a, arm! {movz x(SCRATCH1), #idx >> 1});
            emit(a, arm! {add x(SCRATCH1), x(base), x(SCRATCH1), lsl #4});
            emit(a, arm! {stp d(d1), d(d2), [x(SCRATCH1), #0]});
        }
        idx => {
            emit(a, arm! {movz x(SCRATCH1), #idx & 0xffff});
            emit(a, arm! {movk_lsl16 x(SCRATCH1), #idx >> 16});
            emit(a, arm! {add x(SCRATCH1), x(base), x(SCRATCH1), lsl #3});
            emit(a, arm! {stp d(d1), d(d2), [x(SCRATCH1), #0]});
        }
    }
}

fn load_q_from_mem(a: &mut Assembler, d: u8, base: u8, idx: u32) {
    if idx < 4096 {
        emit(a, arm! {ldr q(d), [x(base), #16*idx]});
    } else if idx < 65536 {
        emit(a, arm! {movz x(SCRATCH1), #idx});
        emit(a, arm! {ldr q(d), [x(base), x(SCRATCH1), lsl #4]});
    } else {
        emit(a, arm! {movz x(SCRATCH1), #idx & 0xffff});
        emit(a, arm! {movk_lsl16 x(SCRATCH1), #idx >> 16});
        emit(a, arm! {ldr q(d), [x(base), x(SCRATCH1), lsl #4]});
    }
}

fn save_q_to_mem(a: &mut Assembler, d: u8, base: u8, idx: u32) {
    if idx < 4096 {
        emit(a, arm! {str q(d), [x(base), #16*idx]});
    } else if idx < 65536 {
        emit(a, arm! {movz x(SCRATCH1), #idx});
        emit(a, arm! {str q(d), [x(base), x(SCRATCH1), lsl #4]});
    } else {
        emit(a, arm! {movz x(SCRATCH1), #idx & 0xffff});
        emit(a, arm! {movk_lsl16 x(SCRATCH1), #idx >> 16});
        emit(a, arm! {str q(d), [x(base), x(SCRATCH1), lsl #4]});
    }
}

fn load_paired_q_from_mem(a: &mut Assembler, d1: u8, d2: u8, base: u8, idx: u32) {
    // the pair forms below address the pair `idx / 2` (e.g. `idx >> 1`, scaled by the pair's
    // size), so they need an even slot; an odd one (only in a corrupt or hand-made MIR) takes two
    // single instructions
    if idx & 1 != 0 {
        load_q_from_mem(a, d1, base, idx);
        load_q_from_mem(a, d2, base, idx + 1);
        return;
    }

    match idx {
        0..64 => emit(a, arm! {ldp q(d1), q(d2), [x(base), #16*idx]}),
        64..256 => {
            emit(a, arm! {add x(SCRATCH1), x(base), #16*idx});
            emit(a, arm! {ldp q(d1), q(d2), [x(SCRATCH1), #0]});
        }
        256..4096 => {
            emit(a, arm! {ldr q(d1), [x(base), #16*idx]});
            emit(a, arm! {ldr q(d2), [x(base), #16*(idx+1)]});
        }
        4096..65536 => {
            emit(a, arm! {movz x(SCRATCH1), #idx});
            emit(a, arm! {add x(SCRATCH1), x(base), x(SCRATCH1), lsl #4});
            emit(a, arm! {ldp q(d1), q(d2), [x(SCRATCH1), #0]});
        }
        65536..131072 => {
            emit(a, arm! {movz x(SCRATCH1), #idx >> 1});
            emit(a, arm! {add x(SCRATCH1), x(base), x(SCRATCH1), lsl #5});
            emit(a, arm! {ldp q(d1), q(d2), [x(SCRATCH1), #0]});
        }
        idx => {
            emit(a, arm! {movz x(SCRATCH1), #idx & 0xffff});
            emit(a, arm! {movk_lsl16 x(SCRATCH1), #idx >> 16});
            emit(a, arm! {add x(SCRATCH1), x(base), x(SCRATCH1), lsl #4});
            emit(a, arm! {ldp q(d1), q(d2), [x(SCRATCH1), #0]});
        }
    }
}

fn save_paired_q_to_mem(a: &mut Assembler, d1: u8, d2: u8, base: u8, idx: u32) {
    // the pair forms below address the pair `idx / 2` (e.g. `idx >> 1`, scaled by the pair's
    // size), so they need an even slot; an odd one (only in a corrupt or hand-made MIR) takes two
    // single instructions
    if idx & 1 != 0 {
        save_q_to_mem(a, d1, base, idx);
        save_q_to_mem(a, d2, base, idx + 1);
        return;
    }

    match idx {
        0..64 => emit(a, arm! {stp q(d1), q(d2), [x(base), #16*idx]}),
        64..256 => {
            emit(a, arm! {add x(SCRATCH1), x(base), #16*idx});
            emit(a, arm! {stp q(d1), q(d2), [x(SCRATCH1), #0]});
        }
        256..4096 => {
            emit(a, arm! {str q(d1), [x(base), #16*idx]});
            emit(a, arm! {str q(d2), [x(base), #16*(idx+1)]});
        }
        4096..65536 => {
            emit(a, arm! {movz x(SCRATCH1), #idx});
            emit(a, arm! {add x(SCRATCH1), x(base), x(SCRATCH1), lsl #4});
            emit(a, arm! {stp q(d1), q(d2), [x(SCRATCH1), #0]});
        }
        65536..131072 => {
            emit(a, arm! {movz x(SCRATCH1), #idx >> 1});
            emit(a, arm! {add x(SCRATCH1), x(base), x(SCRATCH1), lsl #5});
            emit(a, arm! {stp q(d1), q(d2), [x(SCRATCH1), #0]});
        }
        idx => {
            emit(a, arm! {movz x(SCRATCH1), #idx & 0xffff});
            emit(a, arm! {movk_lsl16 x(SCRATCH1), #idx >> 16});
            emit(a, arm! {add x(SCRATCH1), x(base), x(SCRATCH1), lsl #4});
            emit(a, arm! {stp q(d1), q(d2), [x(SCRATCH1), #0]});
        }
    }
}

fn load_d_from_loc(a: &mut Assembler, r: u8, loc: Loc) {
    match loc {
        Loc::Param(idx) => load_d_from_mem(a, r, PARAMS, idx),
        Loc::Stack(idx) => load_d_from_mem(a, r, STACK, idx),
        Loc::Mem(idx) => load_d_from_mem(a, r, MEM, idx),
    }
}

fn load_c_from_loc(a: &mut Assembler, r: u8, loc: Loc) {
    match loc {
        Loc::Param(idx) => load_q_from_mem(a, r, PARAMS, idx / 2),
        Loc::Stack(idx) => load_q_from_mem(a, r, STACK, idx / 2),
        Loc::Mem(idx) => load_q_from_mem(a, r, MEM, idx / 2),
    }
}

fn load_q_from_loc(a: &mut Assembler, r: u8, loc: Loc) {
    match loc {
        Loc::Param(idx) => load_q_from_mem(a, r, PARAMS, idx),
        Loc::Stack(idx) => load_q_from_mem(a, r, STACK, idx),
        Loc::Mem(idx) => load_q_from_mem(a, r, MEM, idx),
    }
}

fn save_d_to_loc(a: &mut Assembler, r: u8, loc: Loc) {
    match loc {
        Loc::Param(idx) => save_d_to_mem(a, r, PARAMS, idx),
        Loc::Stack(idx) => save_d_to_mem(a, r, STACK, idx),
        Loc::Mem(idx) => save_d_to_mem(a, r, MEM, idx),
    }
}

fn save_c_to_loc(a: &mut Assembler, r: u8, loc: Loc) {
    match loc {
        Loc::Param(idx) => save_q_to_mem(a, r, PARAMS, idx / 2),
        Loc::Stack(idx) => save_q_to_mem(a, r, STACK, idx / 2),
        Loc::Mem(idx) => save_q_to_mem(a, r, MEM, idx / 2),
    }
}

fn save_q_to_loc(a: &mut Assembler, r: u8, loc: Loc) {
    match loc {
        Loc::Param(idx) => save_q_to_mem(a, r, PARAMS, idx),
        Loc::Stack(idx) => save_q_to_mem(a, r, STACK, idx),
        Loc::Mem(idx) => save_q_to_mem(a, r, MEM, idx),
    }
}

/*
fn load_paired_d_from_loc(a: &mut Assembler, r1: u8, r2: u8, loc: Loc) {
    match loc {
        Loc::Param(idx) => load_paired_d_from_mem(a, r1, r2, PARAMS, idx),
        Loc::Stack(idx) => load_paired_d_from_mem(a, r1, r2, STACK, idx),
        Loc::Mem(idx) => load_paired_d_from_mem(a, r1, r2, MEM, idx),
    }
}

fn load_paired_c_from_loc(a: &mut Assembler, r1: u8, r2: u8, loc: Loc) {
    match loc {
        Loc::Param(idx) => load_paired_q_from_mem(a, r1, r2, PARAMS, idx / 2),
        Loc::Stack(idx) => load_paired_q_from_mem(a, r1, r2, STACK, idx / 2),
        Loc::Mem(idx) => load_paired_q_from_mem(a, r1, r2, MEM, idx / 2),
    }
}
*/

fn load_paired_q_from_loc(a: &mut Assembler, r1: u8, r2: u8, loc: Loc) {
    match loc {
        Loc::Param(idx) => load_paired_q_from_mem(a, r1, r2, PARAMS, idx),
        Loc::Stack(idx) => load_paired_q_from_mem(a, r1, r2, STACK, idx),
        Loc::Mem(idx) => load_paired_q_from_mem(a, r1, r2, MEM, idx),
    }
}

/*
fn save_paired_d_to_loc(a: &mut Assembler, r1: u8, r2: u8, loc: Loc) {
    match loc {
        Loc::Param(idx) => save_paired_d_to_mem(a, r1, r2, PARAMS, idx),
        Loc::Stack(idx) => save_paired_d_to_mem(a, r1, r2, STACK, idx),
        Loc::Mem(idx) => save_paired_d_to_mem(a, r1, r2, MEM, idx),
    }
}

fn save_paired_c_to_loc(a: &mut Assembler, r1: u8, r2: u8, loc: Loc) {
    match loc {
        Loc::Param(idx) => save_paired_q_to_mem(a, r1, r2, PARAMS, idx / 2),
        Loc::Stack(idx) => save_paired_q_to_mem(a, r1, r2, STACK, idx / 2),
        Loc::Mem(idx) => save_paired_q_to_mem(a, r1, r2, MEM, idx / 2),
    }
}
*/

fn save_paired_q_to_loc(a: &mut Assembler, r1: u8, r2: u8, loc: Loc) {
    match loc {
        Loc::Param(idx) => save_paired_q_to_mem(a, r1, r2, PARAMS, idx),
        Loc::Stack(idx) => save_paired_q_to_mem(a, r1, r2, STACK, idx),
        Loc::Mem(idx) => save_paired_q_to_mem(a, r1, r2, MEM, idx),
    }
}

fn load_x_from_mem(a: &mut Assembler, r: u8, base: u8, idx: u32) {
    assert!(r != 9);

    if idx < 4096 {
        emit(a, arm! {ldr x(r), [x(base), #8*idx]});
    } else if idx < 65536 {
        emit(a, arm! {movz x(SCRATCH1), #idx});
        emit(a, arm! {ldr x(r), [x(base), x(SCRATCH1), lsl #3]});
    } else {
        emit(a, arm! {movz x(SCRATCH1), #idx & 0xffff});
        emit(a, arm! {movk_lsl16 x(SCRATCH1), #idx >> 16});
        emit(a, arm! {ldr x(r), [x(base), x(SCRATCH1), lsl #3]});
    }
}

fn load_x_from_label(a: &mut Assembler, dst: u8, label: &str) {
    load_long(a, dst, label);
}

/// The constant pool at `@consts` (x(CONSTS) points to it), each constant `stride` bytes: 8 (the scalar
/// and complex generators' `ldr d`) or 16 (the SIMD generator's `ldr q`: the double twice, so one load
/// fills both lanes). `@data` is 8-byte aligned; a 16-byte pool starts on a 16-byte boundary.
fn add_consts(a: &mut Assembler, consts: &[f64], stride: usize) {
    if stride == 16 && a.ip() & 15 != 0 {
        a.append_quad(0);
    }
    a.set_label("@consts");
    for (idx, val) in consts.iter().enumerate() {
        let label = format!("_const_{}_", idx);
        a.set_label(label.as_str());
        a.append_quad((*val).to_bits());
        if stride == 16 {
            a.append_quad((*val).to_bits());
        }
    }
}

fn add_func(a: &mut Assembler, op: &str, f: Func) {
    match f {
        Func::Slice {
            f_scalar,
            f_simd,
            env,
            ..
        } => {
            let label = format!("_func_{}_", op);
            a.set_label(label.as_str());
            a.append_quad(f_scalar as u64);

            let label = format!("_simd_{}_", op);
            a.set_label(label.as_str());
            a.append_quad(f_simd as u64);

            let label = format!("_env_{}_", op);
            a.set_label(label.as_str());
            a.append_quad(env as u64);
        }
        Func::App(app) => {
            if let Some(f) = app.scalar_kernel() {
                let label = format!("_func_{}_", op);
                a.set_label(label.as_str());
                a.append_quad(f as usize as u64);
            }

            if let Some(f) = app.simd_kernel() {
                let label = format!("_simd_{}_", op);
                a.set_label(label.as_str());
                a.append_quad(f as usize as u64);
            }
        }
        _ => {
            let label = format!("_func_{}_", op);
            a.set_label(label.as_str());
            a.append_quad(f.func_ptr());
        }
    }
}

fn sub_stack(a: &mut Assembler, size: u32) {
    emit(a, arm! {sub sp, sp, #size & 0x0fff});
    // the shifted immediate has 12 bits: a frame of 16 MB or more takes several
    let mut high = size >> 12;
    while high != 0 {
        let k = high.min(0x0fff);
        emit(a, arm! {sub sp, sp, #k, lsl #12});
        high -= k;
    }
}

/*
fn add_stack(a: &mut Assembler, size: u32) {
    if size >> 12 != 0 {
        emit(a, arm! {add sp, sp, #size >> 12, lsl #12});
    }
    emit(a, arm! {add sp, sp, #size & 0x0fff});
}
*/

fn load_args_helper<F1, F2>(
    a: &mut Assembler,
    config: &Config,
    tables: &mut ArgTables,
    locs: &[Loc],
    ultra: bool,
    n: usize,
    f1: F1,
    f2: F2,
) where
    F1: Fn(&mut Assembler, Loc, Loc),
    F2: Fn(&mut Assembler, u8, Loc),
{
    for (arg, loc) in locs.iter().enumerate() {
        if arg >= n {
            let src = *loc;
            let dst = config.location(arg as u8);
            if src != dst {
                f1(a, src, dst)
            }
        }
    }

    if ultra {
        tables.load(a, locs.get(0..n).unwrap_or(locs));
    } else {
        for (arg, loc) in locs.iter().enumerate() {
            if arg < n {
                f2(a, arg as u8, *loc)
            }
        }
    }
}

fn save_args_helper<F1, F2>(
    a: &mut Assembler,
    config: &Config,
    num_args: u8,
    ultra: bool,
    n: u8,
    f1: F1,
    f2: F2,
) where
    F1: Fn(&mut Assembler, u8),
    F2: Fn(&mut Assembler, u8, Loc),
{
    if ultra {
        // the call's slot table (`ArgTables`, at x(ARGS) + 8 x0): four slot numbers into each of
        // x0, x1, ... (independent loads, two registers each), then x8 := each slot number
        let m = num_args.min(n);
        if m > 0 {
            emit(a, arm! {add x(8), x(ARGS), x(0), lsl #3});
            let regs = m.div_ceil(4) as u32;
            for r in (0..regs).step_by(2) {
                if r + 1 < regs {
                    emit(a, arm! {ldp x(r), x(r + 1), [x(8), #8 * r]});
                } else {
                    emit(a, arm! {ldr x(r), [x(8), #8 * r]});
                }
            }
        }
        for arg in 0..m {
            let r = arg / 4;
            let immr = (arg as u32 % 4) * 16;
            let imml = immr + 15;
            emit(a, arm! {ubfm x(8), x(r), #immr, #imml});
            f1(a, arg)
        }
    } else {
        for arg in 0..num_args.min(n) {
            f2(a, arg, config.location(arg))
        }
    }
}
