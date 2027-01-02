#[macro_use]
mod macros;
pub mod downgrade;

#[cfg(test)]
mod tests;

use super::assembler::{Assembler, Jumper};
use super::code::Func;
use super::config::{Config, ABI_AREA};
use super::generator::{Generator, GeneratorType};
use super::symbol::Loc;
use super::utils::{align_stack, Reg, POW2I_MAGIC};
use anyhow::Result;

const REG_SIZE: u32 = 8;

fn hi(x: u32) -> u32 {
    if x & 0x0800 != 0 {
        (x >> 12) + 1
    } else {
        x >> 12
    }
}

fn lo(x: u32) -> u32 {
    x & 0x0fff
}

pub struct RiscV {
    a: Assembler,
    config: Config,
}

impl RiscV {
    const zero: u8 = 0;
    const ra: u8 = 1;
    const sp: u8 = 2;
    // const gp: u8 = 3;
    // const tp: u8 = 4;
    const t0: u8 = 5;
    const t1: u8 = 6;
    const t2: u8 = 7;
    // const s0: u8 = 8;
    const fp: u8 = 8;
    const s1: u8 = 9;
    const a0: u8 = 10;
    const a1: u8 = 11;
    const a2: u8 = 12;
    const a3: u8 = 13;
    // const a4: u8 = 14;
    // const a5: u8 = 15;
    // const a6: u8 = 16;
    // const a7: u8 = 17;
    const s2: u8 = 18;
    const s3: u8 = 19;
    const s4: u8 = 20;
    const s5: u8 = 21;
    // const s6: u8 = 22;
    // const s7: u8 = 23;
    // const s8: u8 = 24;
    // const s9: u8 = 25;
    // const s10: u8 = 26;
    // const s11: u8 = 27;
    // const t3: u8 = 28;
    // const t4: u8 = 29;
    // const t5: u8 = 30;
    const t6: u8 = 31;

    const ft0: u8 = 0;
    const ft1: u8 = 1;
    const ft2: u8 = 2;
    const ft3: u8 = 3;
    const ft4: u8 = 4;
    const ft5: u8 = 5;
    const ft6: u8 = 6;
    const ft7: u8 = 7;
    const fs0: u8 = 8;
    const fs1: u8 = 9;
    const fa0: u8 = 10;
    const fa1: u8 = 11;
    const fa2: u8 = 12;
    const fa3: u8 = 13;
    const fa4: u8 = 14;
    const fa5: u8 = 15;
    const fa6: u8 = 16;
    const fa7: u8 = 17;
    const fs2: u8 = 18;
    const fs3: u8 = 19;
    const fs4: u8 = 20;
    const fs5: u8 = 21;
    const fs6: u8 = 22;
    const fs7: u8 = 23;
    const fs8: u8 = 24;
    const fs9: u8 = 25;
    const fs10: u8 = 26;
    const fs11: u8 = 27;
    const ft8: u8 = 28;
    const ft9: u8 = 29;
    const ft10: u8 = 30;
    const ft11: u8 = 31;
}

pub(crate) const FMAP: [u8; 32] = [
    RiscV::fa2,
    RiscV::fa3,
    RiscV::fa4,
    RiscV::fa5,
    RiscV::fa6,
    RiscV::fa7,
    RiscV::ft0,
    RiscV::ft1,
    RiscV::ft2,
    RiscV::ft3,
    RiscV::ft4,
    RiscV::ft5,
    RiscV::ft6,
    RiscV::ft7,
    RiscV::ft8,
    RiscV::ft9,
    RiscV::ft10,
    RiscV::ft11,
    RiscV::fs0,
    RiscV::fs1,
    RiscV::fs2,
    RiscV::fs3,
    RiscV::fs4,
    RiscV::fs5,
    RiscV::fs6,
    RiscV::fs7,
    RiscV::fs8,
    RiscV::fs9,
    RiscV::fs10,
    RiscV::fs11,
    RiscV::fa0,
    RiscV::fa1,
];

fn ϕ(r: Reg) -> u8 {
    match r {
        Reg::Ret | Reg::Left => RiscV::fa0,
        Reg::Temp | Reg::Right => RiscV::fa1,
        Reg::Gen(dst) => FMAP[dst as usize],
        Reg::Raw(r) => r,
        Reg::Static(..) => panic!("passing static registers to codegen"),
    }
}

const MEM: u8 = RiscV::s1; // first arg = mem if direct mode, otherwise null
const STATES: u8 = RiscV::s2; // second arg = states+obs if indirect mode, otherwise null
const IDX: u8 = RiscV::s3; // third arg = index if indirect mode
const PARAMS: u8 = RiscV::s4; // fourth arg = params
const STACK: u8 = RiscV::s5;
const SP: u8 = RiscV::sp;

fn emit(a: &mut Assembler, w: u32) {
    a.append_word(w);
}

fn save_nonvolatile_regs(a: &mut Assembler) {
    a.set_label("@self");
    emit(a, rvv! {addi x(RiscV::sp), x(RiscV::sp), -64});

    emit(a, rvv! {sd x(RiscV::ra), x(RiscV::sp), 0});
    emit(a, rvv! {sd x(RiscV::fp), x(RiscV::sp), 8});
    emit(a, rvv! {sd x(MEM), x(RiscV::sp), 16});
    emit(a, rvv! {sd x(STATES), x(RiscV::sp), 24});
    emit(a, rvv! {sd x(IDX), x(RiscV::sp), 32});
    emit(a, rvv! {sd x(PARAMS), x(RiscV::sp), 40});
    emit(a, rvv! {sd x(STACK), x(RiscV::sp), 48});

    emit(a, rvv! {mv x(RiscV::fp), x(RiscV::sp)});

    emit(a, rvv! {mv x(MEM), x(RiscV::a0)});
    emit(a, rvv! {mv x(STATES), x(RiscV::a1)});
    emit(a, rvv! {mv x(IDX), x(RiscV::a2)});
    emit(a, rvv! {mv x(PARAMS), x(RiscV::a3)});
}

fn load_nonvolatile_regs(a: &mut Assembler) {
    emit(a, rvv! {mv x(RiscV::sp), x(RiscV::fp)});

    emit(a, rvv! {ld x(RiscV::ra), x(RiscV::sp), 0});
    emit(a, rvv! {ld x(RiscV::fp), x(RiscV::sp), 8});
    emit(a, rvv! {ld x(MEM), x(RiscV::sp), 16});
    emit(a, rvv! {ld x(STATES), x(RiscV::sp), 24});
    emit(a, rvv! {ld x(IDX), x(RiscV::sp), 32});
    emit(a, rvv! {ld x(PARAMS), x(RiscV::sp), 40});
    emit(a, rvv! {ld x(STACK), x(RiscV::sp), 48});

    emit(a, rvv! {addi x(RiscV::sp), x(RiscV::sp), 64});
}

fn allocate_stack(a: &mut Assembler, size: u32, _with_arena: bool) {
    if size < 2048 {
        emit(a, rvv! {addi x(RiscV::sp), x(RiscV::sp), -(size as i32)});
    } else {
        emit(a, rvv! {lui x(RiscV::t0), hi(size)});
        emit(a, rvv! {addi x(RiscV::t0), x(RiscV::t0), lo(size)});
        emit(a, rvv! {sub x(RiscV::sp), x(RiscV::sp), x(RiscV::t0)});
    }

    emit(a, rvv! {mv x(STACK), x(RiscV::sp)});
}

impl RiscV {
    pub fn new(config: Config) -> RiscV {
        RiscV {
            a: Assembler::new(),
            config,
        }
    }

    fn reg_size(&self) -> u32 {
        8
    }

    fn append_quad(&mut self, u: u64) {
        self.a.append_quad(u);
    }

    fn apply_jumps(&mut self) {
        self.a.apply_jumps();
    }

    fn jump(&mut self, label: &str, code: u32, f: Jumper) {
        self.a.jump(label, code, f)
    }

    fn emit(&mut self, w: u32) {
        self.a.append_word(w);
    }

    /// rd := v, in 11-bit chunks (`ori` takes a 12-bit signed immediate)
    fn load_imm64(&mut self, rd: u8, v: u64) {
        self.emit(rvv! {addi x(rd), x(Self::zero), (v >> 55) as i32});
        let mut shift = 0;
        for k in (0..5).rev() {
            shift += 11;
            let chunk = ((v >> (11 * k)) & 0x7ff) as i32;
            if chunk != 0 {
                self.emit(rvv! {slli x(rd), x(rd), shift});
                self.emit(rvv! {ori x(rd), x(rd), chunk});
                shift = 0;
            }
        }
        if shift != 0 {
            self.emit(rvv! {slli x(rd), x(rd), shift});
        }
    }

    fn call_external(&mut self, op: &str, num_args: usize) -> Result<()> {
        let ofs = ABI_AREA as u32 * REG_SIZE;

        if self.config.is_kernel_func(op) {
            self.emit(rvv! {addi x(Self::a0), x(STACK), 0});
            self.emit(rvv! {addi x(Self::a1), x(Self::zero), 0});
            self.emit(rvv! {addi x(Self::a2), x(Self::zero), 0});
            self.emit(rvv! {addi x(Self::a3), x(STACK), ofs});
        } else {
            self.load_x_from_label(Self::a0, &format!("_env_{}_", op));
            self.emit(rvv! {addi x(Self::a1), x(STACK), ofs});
            // num_args can be SLICE_CAP = 2048, beyond addi's 12-bit signed immediate
            self.li(Self::a2, num_args as i32);
            self.emit(rvv! {addi x(Self::a3), x(STACK), 0});
        }

        if op == "@self" {
            self.call_funclet("@self");
        } else {
            self.j_indirect(&format!("_func_{}_", op), Self::ra);
        }

        self.load_stack(Reg::Ret, 0);
        if self.config.is_complex() {
            self.load_stack(Reg::Temp, 1);
        }

        Ok(())
    }

    fn load_float(&mut self, d: u8, base: u8, offset: u32) {
        if offset < 2048 {
            self.emit(rvv! {fld f(d), x(base), offset});
        } else {
            self.li(Self::t0, offset as i32);
            self.emit(rvv! {add x(Self::t0), x(Self::t0), x(base)});
            self.emit(rvv! {fld f(d), x(Self::t0), 0});
        }
    }

    fn save_float(&mut self, d: u8, base: u8, offset: u32) {
        if offset < 2048 {
            self.emit(rvv! {fsd f(d), x(base), offset});
        } else {
            self.li(Self::t0, offset as i32);
            self.emit(rvv! {add x(Self::t0), x(Self::t0), x(base)});
            self.emit(rvv! {fsd f(d), x(Self::t0), 0});
        }
    }

    fn load_complex(&mut self, xd: Reg, yd: Reg, base: u8, offset: u32) {
        if offset < 2040 {
            self.emit(rvv! {fld f(ϕ(xd)), x(base), offset});
            self.emit(rvv! {fld f(ϕ(yd)), x(base), offset + 8});
        } else {
            self.li(Self::t0, offset as i32);
            self.emit(rvv! {add x(Self::t0), x(Self::t0), x(base)});
            self.emit(rvv! {fld f(ϕ(xd)), x(Self::t0), 0});
            self.emit(rvv! {fld f(ϕ(yd)), x(Self::t0), 8});
        }
    }

    fn save_complex(&mut self, xs: Reg, ys: Reg, base: u8, offset: u32) {
        if offset < 2040 {
            self.emit(rvv! {fsd f(ϕ(xs)), x(base), offset});
            self.emit(rvv! {fsd f(ϕ(ys)), x(base), offset + 8});
        } else {
            self.li(Self::t0, offset as i32);
            self.emit(rvv! {add x(Self::t0), x(Self::t0), x(base)});
            self.emit(rvv! {fsd f(ϕ(xs)), x(Self::t0), 0});
            self.emit(rvv! {fsd f(ϕ(ys)), x(Self::t0), 8});
        }
    }

    /// `true_val` where the bits of the integer register t0 are set, else `false_val`
    fn select_t0(&mut self, dst: Reg, true_val: Reg, false_val: Reg) {
        self.emit(rvv! {fmv.x.d x(Self::t1), f(ϕ(true_val))});
        self.emit(rvv! {fmv.x.d x(Self::t2), f(ϕ(false_val))});
        self.emit(rvv! {xor x(Self::t1), x(Self::t1), x(Self::t2)});
        self.emit(rvv! {and x(Self::t1), x(Self::t1), x(Self::t0)});
        self.emit(rvv! {xor x(Self::t1), x(Self::t1), x(Self::t2)});
        self.emit(rvv! {fmv.d.x f(ϕ(dst)), x(Self::t1)});
    }

    fn load_int(&mut self, d: u8, base: u8, offset: u32) {
        if offset < 2048 {
            self.emit(rvv! {ld x(d), x(base), offset});
        } else {
            self.li(Self::t0, offset as i32);
            self.emit(rvv! {add x(Self::t0), x(Self::t0), x(base)});
            self.emit(rvv! {ld x(d), x(Self::t0), 0});
        }
    }

    fn li(&mut self, dst: u8, val: i32) {
        if !(-2048..2048).contains(&val) {
            self.emit(rvv! {lui x(dst), hi(val as u32)});
            self.emit(rvv! {addi x(dst), x(dst), lo(val as u32)});
        } else {
            self.emit(rvv! {addi x(dst), x(Self::zero), lo(val as u32)});
        }
    }

    fn sub_stack(&mut self, size: u32) {
        if size < 2048 {
            self.emit(rvv! {addi x(Self::sp), x(Self::sp), -(size as i32)});
        } else {
            self.li(Self::t0, -(size as i32));
            self.emit(rvv! {add x(Self::sp), x(Self::sp), x(Self::t0)});
        }
    }

    fn add_stack(&mut self, size: u32) {
        if size < 2048 {
            self.emit(rvv! {addi x(Self::sp), x(Self::sp), size});
        } else {
            self.li(Self::t0, size as i32);
            self.emit(rvv! {add x(Self::sp), x(Self::sp), x(Self::t0)});
        }
    }

    fn load_d_from_loc(&mut self, r: u8, loc: Loc) {
        match loc {
            Loc::Param(idx) => self.load_float(r, PARAMS, 8 * idx),
            Loc::Stack(idx) => self.load_float(r, STACK, 8 * idx),
            Loc::Mem(idx) => self.load_float(r, MEM, 8 * idx),
        }
    }

    fn save_d_to_loc(&mut self, r: u8, loc: Loc) {
        match loc {
            Loc::Param(idx) => self.save_float(r, PARAMS, 8 * idx),
            Loc::Stack(idx) => self.save_float(r, STACK, 8 * idx),
            Loc::Mem(idx) => self.save_float(r, MEM, 8 * idx),
        }
    }

    fn load_c_from_loc(&mut self, r: u8, loc: Loc) {
        let (base, idx) = match loc {
            Loc::Param(idx) => (PARAMS, idx),
            Loc::Stack(idx) => (STACK, idx),
            Loc::Mem(idx) => (MEM, idx),
        };

        let offset = idx * 8;

        if offset < 2040 {
            self.emit(rvv! {fld f(r), x(base), offset});
            self.emit(rvv! {fld f(r+1), x(base), offset + 8});
        } else {
            self.li(Self::t0, offset as i32);
            self.emit(rvv! {add x(Self::t0), x(Self::t0), x(base)});
            self.emit(rvv! {fld f(r), x(Self::t0), 0});
            self.emit(rvv! {fld f(r+1), x(Self::t0), 8});
        }
    }

    fn save_c_to_loc(&mut self, r: u8, loc: Loc) {
        let (base, idx) = match loc {
            Loc::Param(idx) => (PARAMS, idx),
            Loc::Stack(idx) => (STACK, idx),
            Loc::Mem(idx) => (MEM, idx),
        };

        let offset = idx * 8;

        if offset < 2040 {
            self.emit(rvv! {fsd f(r), x(base), offset});
            self.emit(rvv! {fsd f(r+1), x(base), offset + 8});
        } else {
            self.li(Self::t0, offset as i32);
            self.emit(rvv! {add x(Self::t0), x(Self::t0), x(base)});
            self.emit(rvv! {fsd f(r), x(Self::t0), 0});
            self.emit(rvv! {fsd f(r+1), x(Self::t0), 8});
        }
    }

    fn load_x_from_label(&mut self, dst: u8, label: &str) {
        self.jump(
            label,
            0,
            |offset, _| rvv! {auipc x(Self::t0), hi(offset as u32)},
        );

        self.jump(
            label,
            dst as u32,
            |offset, r| rvv! {ld x(r), x(Self::t0), lo((offset + 4) as u32)},
        );
    }

    // jamp to label with the return address in rd
    fn j(&mut self, label: &str, rd: u8) {
        self.jump(
            label,
            0,
            |offset, _| rvv! {auipc x(Self::t0), hi(offset as u32)},
        );

        self.jump(
            label,
            rd as u32,
            |offset, rd| rvv! {jalr x(rd), x(Self::t0), lo((offset + 4) as u32)},
        );
    }

    // jamp to the adresee stored in label with the return address in rd
    fn j_indirect(&mut self, label: &str, rd: u8) {
        self.load_x_from_label(Self::t0, label);
        self.emit(rvv! {jalr x(rd), x(Self::t0), 0});
    }
}

impl Generator for RiscV {
    fn bytes(&mut self) -> Vec<u8> {
        self.a.bytes()
    }

    fn three_address(&self) -> bool {
        true
    }

    fn count_shadows(&self) -> u8 {
        14
    }

    fn what(&self) -> GeneratorType {
        GeneratorType::RiscvScalar(self.config.is_complex())
    }

    fn seal(&mut self) {
        self.apply_jumps();
    }

    /// pads the code to 8 bytes with a `nop`: the constant pool after it holds 8-byte quads, which
    /// `fld` must read aligned (a misaligned load traps, then the kernel emulates it or SIGBUS)
    fn align(&mut self) {
        if self.a.ip() & 7 != 0 {
            self.emit(rvv! {nop});
        }
    }

    fn set_label(&mut self, label: &str) {
        self.a.set_label(label);
    }

    fn mark_data(&mut self) {
        self.a.set_label("@data");
    }

    fn mark(&mut self, label: &str) {
        self.a.set_label(label);
    }

    fn machine_reg(&self, r: Reg) -> Option<u8> {
        match r {
            Reg::Static(..) => None,
            _ => Some(ϕ(r)),
        }
    }

    fn take_labels(&mut self) -> Vec<(usize, String)> {
        self.a.take_labels()
    }

    fn branch(&mut self, label: &str) {
        self.j(label, Self::zero);
    }

    fn branch_if(&mut self, cond: Reg, label: &str, is_else: bool) {
        self.emit(rvv! {fmv.x.d x(Self::t0), f(ϕ(cond))});

        if is_else {
            self.emit(rvv! {beq x(Self::t0), x(Self::zero), 12});
        } else {
            self.emit(rvv! {bne x(Self::t0), x(Self::zero), 12});
        }

        self.j(label, Self::zero);
    }

    fn fuse_load_math(&mut self) {}

    //***********************************/
    fn fmov(&mut self, dst: Reg, s1: Reg) {
        if dst == s1 {
            return;
        }
        self.emit(rvv! {fmv.d f(ϕ(dst)), f(ϕ(s1))});
    }

    fn fxchg(&mut self, _s1: Reg, _s2: Reg) {
        todo!();
    }

    fn load_const(&mut self, dst: Reg, idx: u32) {
        let label = format!("_const_{}_", idx);

        self.jump(
            label.as_str(),
            0,
            |offset, _| rvv! {auipc x(Self::t0), hi(offset as u32)},
        );

        self.jump(
            label.as_str(),
            ϕ(dst) as u32,
            |offset, r| rvv! {fld f(r), x(Self::t0), lo((offset + 4) as u32)},
        );
    }

    fn load_mem(&mut self, dst: Reg, idx: u32) {
        self.load_float(ϕ(dst), MEM, 8 * idx);
    }

    fn save_mem(&mut self, dst: Reg, idx: u32) {
        self.save_float(ϕ(dst), MEM, 8 * idx);
    }

    fn save_mem_result(&mut self, idx: u32) {
        self.save_float(Self::fa0, MEM, 8 * idx);
    }

    fn load_param(&mut self, dst: Reg, idx: u32) {
        self.load_float(ϕ(dst), PARAMS, 8 * idx);
    }

    fn load_stack(&mut self, dst: Reg, idx: u32) {
        self.load_float(ϕ(dst), STACK, 8 * idx);
    }

    fn save_stack(&mut self, dst: Reg, idx: u32) {
        self.save_float(ϕ(dst), STACK, 8 * idx);
    }

    fn load_mem_complex(&mut self, xd: Reg, yd: Reg, idx: u32) {
        self.load_complex(xd, yd, MEM, 8 * idx);
    }

    fn save_mem_complex(&mut self, xs: Reg, ys: Reg, idx: u32) {
        self.save_complex(xs, ys, MEM, 8 * idx);
    }

    fn load_param_complex(&mut self, xd: Reg, yd: Reg, idx: u32) {
        self.load_complex(xd, yd, PARAMS, 8 * idx);
    }

    fn load_stack_complex(&mut self, xd: Reg, yd: Reg, idx: u32) {
        self.load_complex(xd, yd, STACK, 8 * idx);
    }

    fn save_stack_complex(&mut self, xs: Reg, ys: Reg, idx: u32) {
        self.save_complex(xs, ys, STACK, 8 * idx);
    }

    fn save_stack_result(&mut self, idx: u32) {
        self.save_stack(Reg::Ret, idx);
    }

    fn load_args(&mut self, locs: Vec<Loc>, _ultra: bool) {
        let n = 32;
        for (arg, loc) in locs.iter().enumerate().skip(n) {
            self.load_d_from_loc(0, *loc);
            self.save_d_to_loc(0, self.config.location(arg as u8));
        }

        for (arg, loc) in locs.iter().enumerate().take(n) {
            self.load_d_from_loc(arg as u8, *loc);
        }
    }

    fn save_args(&mut self, num_args: u8, ultra: bool) {
        self.save_args_from(0, num_args, ultra)
    }

    fn save_args_from(&mut self, first: u8, num_args: u8, ultra: bool) {
        // no ultra here: the caller passes the arguments in registers, so the `_ultra` entry is
        // empty and falls through to the plain entry, which saves them
        if ultra {
            return;
        }

        for arg in first..num_args.min(32) {
            self.save_d_to_loc(arg, self.config.location(arg));
        }
    }

    fn load_args_complex(&mut self, locs: Vec<Loc>, _ultra: bool) {
        let n = 16;
        for (arg, loc) in locs.iter().enumerate().skip(n) {
            self.load_c_from_loc(0, *loc);
            self.save_c_to_loc(0, self.config.location(arg as u8));
        }

        for (arg, loc) in locs.iter().enumerate().take(n) {
            self.load_c_from_loc(2 * arg as u8, *loc);
        }
    }

    fn save_args_complex(&mut self, num_args: u8, ultra: bool) {
        self.save_args_complex_from(0, num_args, ultra)
    }

    fn save_args_complex_from(&mut self, first: u8, num_args: u8, ultra: bool) {
        // no ultra here: the caller passes the arguments in registers, so the `_ultra` entry is
        // empty and falls through to the plain entry, which saves them
        if ultra {
            return;
        }

        for arg in first..num_args.min(16) {
            self.save_c_to_loc(2 * arg, self.config.location(arg));
        }
    }

    fn neg(&mut self, dst: Reg, s1: Reg) {
        self.emit(rvv! {fneg.d f(ϕ(dst)), f(ϕ(s1))});
    }

    fn sign(&mut self, dst: Reg, s1: Reg) {
        self.emit(rvv! {fmv.d.x f(ϕ(Reg::Temp)), x(Self::zero)});
        self.emit(rvv! {fsgnj.d f(ϕ(dst)), f(ϕ(Reg::Temp)), f(ϕ(s1))});
    }

    fn abs(&mut self, dst: Reg, s1: Reg) {
        self.emit(rvv! {fabs.d f(ϕ(dst)), f(ϕ(s1))});
    }

    fn abs2(&mut self, dst: Reg, s1: Reg) {
        self.times(dst, s1, s1);
    }

    fn times_i(&mut self, _dst: Reg, _s1: Reg) {}

    fn times_neg_i(&mut self, _dst: Reg, _s1: Reg) {}

    fn root(&mut self, dst: Reg, s1: Reg) {
        self.emit(rvv! {fsqrt.d f(ϕ(dst)), f(ϕ(s1))});
    }

    fn real_root(&mut self, dst: Reg, s1: Reg) {
        self.root(dst, s1);
    }

    fn recip(&mut self, dst: Reg, s1: Reg) {
        self.emit(rvv! {addi x(Self::t0), x(Self::zero), 1});
        self.emit(rvv! {fcvt.d.w f(Self::fa0), x(Self::t0)});
        self.emit(rvv! {fdiv.d f(ϕ(dst)), f(Self::fa0), f(ϕ(s1))});
    }

    fn half(&mut self, dst: Reg, s1: Reg) {
        self.emit(rvv! {addi x(Self::t0), x(Self::zero), 2});
        self.emit(rvv! {fcvt.d.w f(Self::fa0), x(Self::t0)});
        self.emit(rvv! {fdiv.d f(ϕ(dst)), f(ϕ(s1)), f(Self::fa0)});
    }

    fn round(&mut self, dst: Reg, s1: Reg) {
        self.emit(rvv! {fcvt.l.d x(Self::t0), f(ϕ(s1)), 0});
        self.emit(rvv! {fcvt.d.l f(ϕ(dst)), x(Self::t0)});
    }

    fn trunc(&mut self, dst: Reg, s1: Reg) {
        self.emit(rvv! {fcvt.l.d x(Self::t0), f(ϕ(s1)), 1});
        self.emit(rvv! {fcvt.d.l f(ϕ(dst)), x(Self::t0)});
    }

    fn floor(&mut self, dst: Reg, s1: Reg) {
        self.emit(rvv! {fcvt.l.d x(Self::t0), f(ϕ(s1)), 2});
        self.emit(rvv! {fcvt.d.l f(ϕ(dst)), x(Self::t0)});
    }

    fn ceiling(&mut self, dst: Reg, s1: Reg) {
        self.emit(rvv! {fcvt.l.d x(Self::t0), f(ϕ(s1)), 3});
        self.emit(rvv! {fcvt.d.l f(ϕ(dst)), x(Self::t0)});
    }

    fn frac(&mut self, dst: Reg, s1: Reg) {
        self.floor(Reg::Temp, s1);
        self.minus(dst, s1, Reg::Temp);
    }

    // the exponent-field operations (`utils::pow2i`, `getexp`, `getmant`); they use t0 and t1.
    // Every floating-point register is in `FMAP`, and the wide pool (27) allocates ft11, so
    // `pow2i` puts its constant in `dst` when it is not `s1`, and otherwise in fs11 (Gen(29),
    // which no pool allocates, but callee-saved and saved only when the MIR uses it), whose value
    // t1 keeps meanwhile.
    fn pow2i(&mut self, dst: Reg, s1: Reg) {
        self.load_imm64(Self::t0, POW2I_MAGIC);
        if ϕ(dst) != ϕ(s1) {
            self.emit(rvv! {fmv.d.x f(ϕ(dst)), x(Self::t0)});
            self.emit(rvv! {fadd.d f(ϕ(dst)), f(ϕ(s1)), f(ϕ(dst))});
        } else {
            // (fs10 if the operand is fs11 itself, as hand-written MIR may have it)
            let k = if ϕ(dst) == Self::fs11 {
                Self::fs10
            } else {
                Self::fs11
            };
            self.emit(rvv! {fmv.x.d x(Self::t1), f(k)});
            self.emit(rvv! {fmv.d.x f(k), x(Self::t0)});
            self.emit(rvv! {fadd.d f(ϕ(dst)), f(ϕ(s1)), f(k)});
            self.emit(rvv! {fmv.d.x f(k), x(Self::t1)});
        }
        self.emit(rvv! {fmv.x.d x(Self::t0), f(ϕ(dst))});
        self.emit(rvv! {slli x(Self::t0), x(Self::t0), 52});
        self.emit(rvv! {fmv.d.x f(ϕ(dst)), x(Self::t0)});
    }

    fn getexp(&mut self, dst: Reg, s1: Reg) {
        self.emit(rvv! {fmv.x.d x(Self::t0), f(ϕ(s1))});
        self.emit(rvv! {slli x(Self::t0), x(Self::t0), 1});
        self.emit(rvv! {srli x(Self::t0), x(Self::t0), 53});
        self.emit(rvv! {addi x(Self::t0), x(Self::t0), -1023});
        self.emit(rvv! {fcvt.d.l f(ϕ(dst)), x(Self::t0)});
    }

    fn getmant(&mut self, dst: Reg, s1: Reg) {
        self.emit(rvv! {fmv.x.d x(Self::t0), f(ϕ(s1))});
        self.emit(rvv! {slli x(Self::t1), x(Self::t0), 12});
        self.emit(rvv! {srli x(Self::t1), x(Self::t1), 12}); // the mantissa
        self.emit(rvv! {srli x(Self::t0), x(Self::t0), 63});
        self.emit(rvv! {slli x(Self::t0), x(Self::t0), 63}); // the sign
        self.emit(rvv! {or x(Self::t0), x(Self::t0), x(Self::t1)});
        self.emit(rvv! {addi x(Self::t1), x(Self::zero), 0x3ff});
        self.emit(rvv! {slli x(Self::t1), x(Self::t1), 52}); // the exponent of 1.0
        self.emit(rvv! {or x(Self::t0), x(Self::t0), x(Self::t1)});
        self.emit(rvv! {fmv.d.x f(ϕ(dst)), x(Self::t0)});
    }

    fn plus(&mut self, dst: Reg, s1: Reg, s2: Reg) {
        self.emit(rvv! {fadd.d f(ϕ(dst)), f(ϕ(s1)), f(ϕ(s2))});
    }

    fn minus(&mut self, dst: Reg, s1: Reg, s2: Reg) {
        self.emit(rvv! {fsub.d f(ϕ(dst)), f(ϕ(s1)), f(ϕ(s2))});
    }

    fn times(&mut self, dst: Reg, s1: Reg, s2: Reg) {
        self.emit(rvv! {fmul.d f(ϕ(dst)), f(ϕ(s1)), f(ϕ(s2))});
    }

    fn divide(&mut self, dst: Reg, s1: Reg, s2: Reg) {
        self.emit(rvv! {fdiv.d f(ϕ(dst)), f(ϕ(s1)), f(ϕ(s2))});
    }

    fn times_complex(&mut self, xd: Reg, yd: Reg, x1: Reg, y1: Reg, x2: Reg, y2: Reg) -> bool {
        let xt = Reg::Gen(2);
        let yt = Reg::Gen(3);

        self.times(xt, y1, y2);
        self.fused_mul_sub(xt, x1, x2, xt);
        self.times(yt, x1, y2);
        self.fused_mul_add(yd, x2, y1, yt);
        self.fmov(xd, xt);

        true
    }

    fn divide_complex(&mut self, xd: Reg, yd: Reg, x1: Reg, y1: Reg, x2: Reg, y2: Reg) -> bool {
        let xt = Reg::Gen(2);
        let yt = Reg::Gen(3);
        let t = Reg::Temp;

        self.times(xt, y1, y2);
        self.fused_mul_add(xt, x1, x2, xt);
        self.times(yt, x1, y2);
        self.fused_mul_sub(yt, x2, y1, yt);
        self.times(t, x2, x2);
        self.fused_mul_add(t, y2, y2, t);
        self.divide(xd, xt, t);
        self.divide(yd, yt, t);

        true
    }

    fn support_times2(&self) -> bool {
        false
    }

    fn times2_loc(&mut self, _d1: Reg, _s1: Reg, _l1: Loc, _d2: Reg, _s2: Reg, _l2: Loc) {
        unreachable!()
    }

    fn real(&mut self, dst: Reg, s1: Reg) {
        self.fmov(dst, s1);
    }

    fn imaginary(&mut self, dst: Reg, _s1: Reg) {
        self.xor(dst, dst, dst);
    }

    fn conjugate(&mut self, dst: Reg, s1: Reg) {
        self.fmov(dst, s1);
    }

    fn complex(&mut self, dst: Reg, s1: Reg, _s2: Reg) {
        self.fmov(dst, s1);
    }

    fn gt(&mut self, dst: Reg, s1: Reg, s2: Reg) {
        self.emit(rvv! {fgt.d x(Self::t0), f(ϕ(s1)), f(ϕ(s2))});
        self.emit(rvv! {neg x(Self::t0), x(Self::t0)});
        self.emit(rvv! {fmv.d.x f(ϕ(dst)), x(Self::t0)});
    }

    fn geq(&mut self, dst: Reg, s1: Reg, s2: Reg) {
        self.emit(rvv! {fge.d x(Self::t0), f(ϕ(s1)), f(ϕ(s2))});
        self.emit(rvv! {neg x(Self::t0), x(Self::t0)});
        self.emit(rvv! {fmv.d.x f(ϕ(dst)), x(Self::t0)});
    }

    fn lt(&mut self, dst: Reg, s1: Reg, s2: Reg) {
        self.emit(rvv! {flt.d x(Self::t0), f(ϕ(s1)), f(ϕ(s2))});
        self.emit(rvv! {neg x(Self::t0), x(Self::t0)});
        self.emit(rvv! {fmv.d.x f(ϕ(dst)), x(Self::t0)});
    }

    fn leq(&mut self, dst: Reg, s1: Reg, s2: Reg) {
        self.emit(rvv! {fle.d x(Self::t0), f(ϕ(s1)), f(ϕ(s2))});
        self.emit(rvv! {neg x(Self::t0), x(Self::t0)});
        self.emit(rvv! {fmv.d.x f(ϕ(dst)), x(Self::t0)});
    }

    fn eq(&mut self, dst: Reg, s1: Reg, s2: Reg) {
        self.emit(rvv! {feq.d x(Self::t0), f(ϕ(s1)), f(ϕ(s2))});
        self.emit(rvv! {neg x(Self::t0), x(Self::t0)});
        self.emit(rvv! {fmv.d.x f(ϕ(dst)), x(Self::t0)});
    }

    fn neq(&mut self, dst: Reg, s1: Reg, s2: Reg) {
        self.emit(rvv! {feq.d x(Self::t0), f(ϕ(s1)), f(ϕ(s2))});
        self.emit(rvv! {neg x(Self::t0), x(Self::t0)});
        self.emit(rvv! {not x(Self::t0), x(Self::t0)});
        self.emit(rvv! {fmv.d.x f(ϕ(dst)), x(Self::t0)});
    }

    fn and(&mut self, dst: Reg, s1: Reg, s2: Reg) {
        self.emit(rvv! {fmv.x.d x(Self::t0), f(ϕ(s1))});
        self.emit(rvv! {fmv.x.d x(Self::t1), f(ϕ(s2))});
        self.emit(rvv! {and x(Self::t0), x(Self::t0), x(Self::t1)});
        self.emit(rvv! {fmv.d.x f(ϕ(dst)), x(Self::t0)});
    }

    fn andnot(&mut self, dst: Reg, s1: Reg, s2: Reg) {
        self.emit(rvv! {fmv.x.d x(Self::t0), f(ϕ(s1))});
        self.emit(rvv! {not x(Self::t0), x(Self::t0)});
        self.emit(rvv! {fmv.x.d x(Self::t1), f(ϕ(s2))});
        self.emit(rvv! {and x(Self::t0), x(Self::t0), x(Self::t1)});
        self.emit(rvv! {fmv.d.x f(ϕ(dst)), x(Self::t0)});
    }

    fn or(&mut self, dst: Reg, s1: Reg, s2: Reg) {
        self.emit(rvv! {fmv.x.d x(Self::t0), f(ϕ(s1))});
        self.emit(rvv! {fmv.x.d x(Self::t1), f(ϕ(s2))});
        self.emit(rvv! {or x(Self::t0), x(Self::t0), x(Self::t1)});
        self.emit(rvv! {fmv.d.x f(ϕ(dst)), x(Self::t0)});
    }

    fn xor(&mut self, dst: Reg, s1: Reg, s2: Reg) {
        if s1 == s2 {
            // zeroing dst
            self.emit(rvv! {fmv.d.x f(ϕ(dst)), x(Self::zero)});
        } else {
            self.emit(rvv! {fmv.x.d x(Self::t0), f(ϕ(s1))});
            self.emit(rvv! {fmv.x.d x(Self::t1), f(ϕ(s2))});
            self.emit(rvv! {xor x(Self::t0), x(Self::t0), x(Self::t1)});
            self.emit(rvv! {fmv.d.x f(ϕ(dst)), x(Self::t0)});
        }
    }

    fn not(&mut self, dst: Reg, s1: Reg) {
        self.emit(rvv! {fmv.x.d x(Self::t0), f(ϕ(s1))});
        self.emit(rvv! {not x(Self::t0), x(Self::t0)});
        self.emit(rvv! {fmv.d.x f(ϕ(dst)), x(Self::t0)});
    }

    fn fused_mul_add(&mut self, dst: Reg, s1: Reg, s2: Reg, s3: Reg) {
        self.emit(rvv! {fmadd.d f(ϕ(dst)), f(ϕ(s1)), f(ϕ(s2)), f(ϕ(s3))});
    }

    // fused_mul_sub is s1 * s2 - s3, corresponding to fnmsub in aarch64,
    // vmsub... in amd64 and fmsub in risc v
    fn fused_mul_sub(&mut self, dst: Reg, s1: Reg, s2: Reg, s3: Reg) {
        self.emit(rvv! {fmsub.d f(ϕ(dst)), f(ϕ(s1)), f(ϕ(s2)), f(ϕ(s3))});
    }

    // fused_neg_mul_add is s3 - s1 * s2, corresponding to fmsub in aarch64,
    // vnmadd... in amd64 and fnmsub in risc v
    fn fused_neg_mul_add(&mut self, dst: Reg, s1: Reg, s2: Reg, s3: Reg) {
        self.emit(rvv! {fnmsub.d f(ϕ(dst)), f(ϕ(s1)), f(ϕ(s2)), f(ϕ(s3))});
    }

    // fused_neg_mul_sub is -s3 - s1 * s2, corresponding to fnmadd in aarch64,
    // vnmsub... in amd64 and fnmadd in risc v
    fn fused_neg_mul_sub(&mut self, dst: Reg, s1: Reg, s2: Reg, s3: Reg) {
        self.emit(rvv! {fnmadd.d f(ϕ(dst)), f(ϕ(s1)), f(ϕ(s2)), f(ϕ(s3))});
    }

    fn add_consts(&mut self, consts: &[f64]) {
        for (idx, val) in consts.iter().enumerate() {
            let label = format!("_const_{}_", idx);
            self.set_label(label.as_str());
            self.append_quad((*val).to_bits());
        }
    }

    fn add_func(&mut self, op: &str, f: Func) {
        match f {
            Func::Slice { f_scalar, env, .. } => {
                let label = format!("_func_{}_", op);
                self.set_label(label.as_str());
                self.append_quad(f_scalar as u64);

                let label = format!("_env_{}_", op);
                self.set_label(label.as_str());
                self.append_quad(env as u64);
            }
            Func::App(app) => {
                if let Some(f) = app.scalar_kernel() {
                    let label = format!("_func_{}_", op);
                    self.set_label(label.as_str());
                    self.append_quad(f as usize as u64);
                }
            }
            _ => {
                let label = format!("_func_{}_", op);
                self.set_label(label.as_str());
                self.append_quad(f.func_ptr());
            }
        }
    }

    fn call(&mut self, op: &str, num_args: usize) -> Result<()> {
        if self.config.is_external_func(op) {
            return self.call_external(op, num_args);
        }

        self.j_indirect(&format!("_func_{}_", op), Self::ra);
        Ok(())
    }

    fn call_complex(&mut self, op: &str, num_args: usize) -> Result<()> {
        self.emit(rvv! {mv x(Self::a0), x(STACK)});

        if num_args == 2 {
            self.save_stack(Reg::Gen(0), 0);
            self.save_stack(Reg::Gen(1), 1);
        }

        self.call(op, num_args)?;

        self.load_stack(Reg::Ret, 0);
        self.load_stack(Reg::Temp, 1);
        Ok(())
    }

    fn call_funclet(&mut self, label: &str) {
        if crate::mir::is_leaf_funclet(label) {
            self.emit(rvv! {mv x(Self::t6), x(Self::ra)});
            self.j(label, Self::ra);
            self.emit(rvv! {mv x(Self::ra), x(Self::t6)});
            return;
        }

        // jal puts the return address in ra: a subroutine that calls another one would lose its
        // own and its `ret` would return into itself, so ra is saved on the stack around every
        // call (as on aarch64). The kernels address their slots through x(STACK), not sp.
        self.emit(rvv! {addi x(SP), x(SP), -16});
        self.emit(rvv! {sd x(Self::ra), x(SP), 0});
        self.j(label, Self::ra);
        self.emit(rvv! {ld x(Self::ra), x(SP), 0});
        self.emit(rvv! {addi x(SP), x(SP), 16});
    }

    fn ret(&mut self) {
        self.emit(rvv! {ret});
    }

    fn select(&mut self, dst: Reg, cond: Reg, true_val: Reg, false_val: Reg) {
        if true_val == false_val {
            self.fmov(dst, true_val);
        } else {
            self.emit(rvv! {fmv.x.d x(Self::t0), f(ϕ(cond))});
            self.select_t0(dst, true_val, false_val);
        }
    }

    fn min(&mut self, dst: Reg, s1: Reg, s2: Reg) {
        // not fmin.d, whose rules for a NaN and for zeros differ
        self.emit(rvv! {flt.d x(Self::t0), f(ϕ(s1)), f(ϕ(s2))});
        self.emit(rvv! {neg x(Self::t0), x(Self::t0)});
        self.select_t0(dst, s1, s2);
    }

    fn max(&mut self, dst: Reg, s1: Reg, s2: Reg) {
        // not fmax.d, whose rules for a NaN and for zeros differ
        self.emit(rvv! {flt.d x(Self::t0), f(ϕ(s2)), f(ϕ(s1))});
        self.emit(rvv! {neg x(Self::t0), x(Self::t0)});
        self.select_t0(dst, s1, s2);
    }

    fn ifelse(&mut self, dst: Reg, true_val: Reg, false_val: Reg, idx: u32) {
        self.load_int(Self::t0, STACK, 8 * idx);
        self.select_t0(dst, true_val, false_val);
    }

    /********************************************************/

    fn prologue_fast(&mut self, cap: usize, count_states: usize, count_obs: usize) {
        self.sub_stack(32);

        self.emit(rvv! {sd x(Self::ra), x(SP), 0});
        self.emit(rvv! {sd x(Self::fp), x(SP), 8});
        self.emit(rvv! {sd x(MEM), x(SP), 16});
        self.emit(rvv! {sd x(STACK), x(SP), 24});
        self.emit(rvv! {mv x(Self::fp), x(SP)});

        let frame_size = align_stack((count_states + count_obs) as u32 * self.reg_size());
        self.sub_stack(frame_size);
        self.emit(rvv! {mv x(MEM), x(Self::sp)});

        let stack_size = align_stack(cap as u32 * self.reg_size());
        self.sub_stack(stack_size);
        self.emit(rvv! {mv x(STACK), x(Self::sp)});

        for i in 0..count_states {
            self.emit(rvv! {fsd f(Self::fa0 + i as u8), x(MEM), 8 * i});
        }
    }

    fn epilogue_fast(
        &mut self,
        _cap: usize,
        _count_states: usize,
        _count_obs: usize,
        idx_ret: i32,
    ) {
        self.emit(rvv! {fld f(Self::fa0), x(MEM), 8*idx_ret});

        self.emit(rvv! {mv x(SP), x(Self::fp)});
        self.emit(rvv! {ld x(Self::ra), x(SP), 0});
        self.emit(rvv! {ld x(Self::fp), x(SP), 8});
        self.emit(rvv! {ld x(MEM), x(SP), 16});
        self.emit(rvv! {ld x(STACK), x(SP), 24});

        self.add_stack(32);

        self.emit(rvv! {xor x(RiscV::a0), x(RiscV::a0), x(RiscV::a0)});
        self.emit(rvv! {ret});
    }

    /*
     * MEM => first arg = mem if direct mode, otherwise null
     * STATES => second arg = states+obs if indirect mode, otherwise null
     * IDX => third arg = index if indirect mode
     * PARAMS => fourth arg = params
     */
    fn prologue_indirect(
        &mut self,
        cap: usize,
        count_states: usize,
        count_obs: usize,
        _count_params: usize,
    ) {
        save_nonvolatile_regs(&mut self.a);

        self.jump(
            "@main",
            0,
            |offset, _| rvv! {beq x(STATES), x(Self::zero), offset},
        );

        let size = align_stack((count_states + count_obs) as u32 * self.reg_size());
        self.sub_stack(size);
        self.emit(rvv! {mv x(MEM), x(SP)});
        self.emit(rvv! {slli x(IDX), x(IDX), 3});

        if count_states > 16 {
            self.emit(rvv! {mv x(Self::t1), x(MEM)});
            self.li(Self::t2, count_states as i32);

            self.set_label("@pro");
            self.prologue_inner();
            self.emit(rvv! {addi x(Self::t2), x(Self::t2), -1});

            self.jump("@pro", 0, |offset, _| {
                rvv! {bne x(Self::t2), x(Self::zero), offset}
            });
        } else if count_states > 0 {
            self.emit(rvv! {mv x(Self::t1), x(MEM)});

            for _ in 0..count_states {
                self.prologue_inner();
            }
        }

        // TODO: may save idx (RDX) as double in RBP + 8/32 * count_states

        self.set_label("@main");
        let stack_size = align_stack(cap as u32 * self.reg_size());
        allocate_stack(&mut self.a, stack_size, false);
    }

    fn epilogue_indirect(
        &mut self,
        _cap: usize,
        count_states: usize,
        count_obs: usize,
        _count_params: usize,
    ) {
        self.jump("@done", 0, |offset, _| {
            rvv! {beq x(STATES), x(Self::zero), offset}
        });

        if count_obs > 16 {
            self.li(Self::t1, 8 * count_states as i32);
            self.emit(rvv! {add x(Self::t1), x(Self::t1), x(MEM)});
            self.li(Self::t2, count_obs as i32);

            self.set_label("@epi");
            self.epilogue_inner();
            self.emit(rvv! {addi x(Self::t2), x(Self::t2), -1});

            self.jump("@epi", 0, |offset, _| {
                rvv! {bne x(Self::t2), x(Self::zero), offset}
            });
        } else if count_obs > 0 {
            self.li(Self::t1, 8 * count_states as i32);
            self.emit(rvv! {add x(Self::t1), x(Self::t1), x(MEM)});

            for _ in 0..count_obs {
                self.epilogue_inner();
            }
        }

        self.set_label("@done");
        load_nonvolatile_regs(&mut self.a);
        self.emit(rvv! {xor x(RiscV::a0), x(RiscV::a0), x(RiscV::a0)});
        self.emit(rvv! {ret});
    }

    fn save_used_registers(&mut self, used: &[Reg]) {
        for r in used {
            let phys_reg = ϕ(*r);
            if (8..=9).contains(&phys_reg) {
                self.save_stack(*r, (phys_reg - 4) as u32);
            } else if (18..=27).contains(&phys_reg) {
                self.save_stack(*r, (phys_reg - 12) as u32);
            }
        }
    }

    fn load_used_registers(&mut self, used: &[Reg]) {
        self.set_label("@success");
        self.emit(rvv! {addi x(Self::a0), x(Self::zero), 0});
        self.set_label("@epilogue");

        for r in used {
            let phys_reg = ϕ(*r);
            if (8..=9).contains(&phys_reg) {
                self.load_stack(*r, (phys_reg - 4) as u32);
            } else if (18..=27).contains(&phys_reg) {
                self.load_stack(*r, (phys_reg - 12) as u32);
            }
        }
    }
}

impl RiscV {
    fn prologue_inner(&mut self) {
        self.emit(rvv! {ld x(Self::t0), x(STATES), 0});
        self.emit(rvv! {add x(Self::t0), x(Self::t0), x(IDX)});

        self.emit(rvv! {fld f(Self::fa0), x(Self::t0), 0});
        self.emit(rvv! {fsd f(Self::fa0), x(Self::t1), 0});

        self.emit(rvv! {addi x(STATES), x(STATES), 2*8});
        self.emit(rvv! {addi x(Self::t1), x(Self::t1), 8});
    }

    fn epilogue_inner(&mut self) {
        self.emit(rvv! {ld x(Self::t0), x(STATES), 0});
        self.emit(rvv! {add x(Self::t0), x(Self::t0), x(IDX)});

        self.emit(rvv! {fld f(Self::fa0), x(Self::t1), 0});
        self.emit(rvv! {fsd f(Self::fa0), x(Self::t0), 0});

        self.emit(rvv! {addi x(STATES), x(STATES), 2*8});
        self.emit(rvv! {addi x(Self::t1), x(Self::t1), 8});
    }
}
