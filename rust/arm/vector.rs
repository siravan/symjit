use anyhow::{anyhow, Result};

use crate::assembler::{Assembler, Jumper};
use crate::code::Func;
use crate::config::{Config, KernelType, ABI_AREA};
use crate::generator::{Generator, GeneratorType, StackRegions};
use crate::symbol::Loc;
use crate::utils::{align_stack, Reg};

use super::downgrade::ROWS_STUB;
use super::*;

const REG_SIZE: u32 = 16;

pub struct ArmSimdGenerator {
    a: Assembler,
    config: Config,
    exponent: ExponentConsts,
}

impl ArmSimdGenerator {
    pub fn new(config: Config) -> ArmSimdGenerator {
        ArmSimdGenerator {
            a: Assembler::new(),
            config,
            exponent: ExponentConsts::default(),
        }
    }

    pub fn jump(&mut self, label: &str, code: u32, f: Jumper) {
        self.a.jump(label, code, f)
    }

    pub fn jump_abs(&mut self, label: &str, code: u32, f: Jumper) {
        self.a.jump_abs(label, code, f);
    }

    pub fn ip(&self) -> usize {
        self.a.ip()
    }

    fn apply_jumps(&mut self) {
        self.a.apply_jumps();
    }

    fn emit(&mut self, w: u32) {
        self.a.append_word(w);
    }

    fn call_external(&mut self, op: &str, num_args: usize) -> Result<()> {
        let ofs = ABI_AREA as u32 * REG_SIZE;
        let ker = self.config.is_kernel_func(op);

        if ker {
            self.emit(arm! {add x(0), x(STACK), #0});
            self.emit(arm! {eor x(1), x(1), x(1)});
            self.emit(arm! {eor x(2), x(2), x(2)});
            self.emit(arm! {add x(3), x(STACK), #ofs});
        } else {
            load_x_from_label(&mut self.a, 0, &format!("_env_{}_", op));
            self.emit(arm! {add x(1), x(STACK), #ofs});
            self.emit(arm! {movz x(2), #num_args});
            self.emit(arm! {add x(3), x(STACK), #0});
        }

        if op == "@self" {
            self.call_funclet("@self");
        } else {
            let label = format!("_simd_{}_", op);
            load_long(&mut self.a, CALL, &label);
            self.emit(arm! {blr x(CALL)});
        }

        if ker {
            // a kernel returns nonzero when its lanes took different branches (without
            // `simd_branch`): this kernel stops as well, and the rows are computed by the
            // scalar kernel
            self.emit(arm! {tst x(0), x(0)});
            let l = self.a.create_label();
            self.jump(&l, 0, |offset, _| arm! {b.eq label(offset)});
            self.branch("@epilogue");
            self.set_label(&l);
        }

        if self.config.is_complex() {
            let l2 = self.a.create_label();

            if !ker {
                self.emit(arm! {tst x(0), x(0)});
                let l1 = self.a.create_label();
                self.jump(&l1, 0, |offset, _| arm! {b.eq label(offset)});
                self.emit(arm! {ldr q(2), [x(STACK), #0]});
                self.emit(arm! {ldr q(3), [x(STACK), #16]});
                self.emit(arm! {uzp1 q(0), q(2), q(3)});
                self.emit(arm! {uzp2 q(1), q(2), q(3)});

                self.branch(&l2);
                self.set_label(&l1);
            }

            self.emit(arm! {ldr q(0), [x(STACK), #0]});
            self.emit(arm! {ldr q(1), [x(STACK), #16]});
            self.set_label(&l2);
        } else {
            self.emit(arm! {ldr q(0), [x(STACK), #0]});
        }

        Ok(())
    }

    fn sub_stack(&mut self, size: u32) {
        sub_stack(&mut self.a, size);
    }

    /*
    fn add_stack(&mut self, size: u32) {
        if size >> 12 != 0 {
            self.emit(arm! {add x(STACK), sp, #size >> 12, lsl #12});
        }
        self.emit(arm! {add sp, sp, #size & 0x0fff});
    }
    */
}

impl Generator for ArmSimdGenerator {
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
        GeneratorType::ArmVector(self.config.is_complex())
    }

    fn seal(&mut self) {
        self.apply_jumps();
    }

    fn align(&mut self) {
        if self.a.ip() & 7 != 0 {
            self.emit(arm! {nop});
        }
    }

    fn set_label(&mut self, label: &str) {
        self.a.set_label(label);
    }

    fn mark_data(&mut self) {
        // the constants are 16-byte aligned (add_consts): label the data where they start
        while self.a.ip() & 15 != 0 {
            self.emit(arm! {nop});
        }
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
        self.jump(label, 0, |offset, _| arm! {b label(offset)});
    }

    fn branch_if(&mut self, cond: Reg, label: &str, is_else: bool) {
        self.emit(arm! {umov x(1), v(ϕ(cond)).d[0]});
        self.emit(arm! {umov x(2), v(ϕ(cond)).d[1]});
        self.emit(arm! {eor x(0), x(1), x(2)});

        if !self.config.simd_branch() && !crate::libm::any_lanes(label) {
            // throw an exception if the lanes are not coincidental (x0 == 1)
            let l1 = self.a.create_label();
            self.jump(&l1, 0, |offset, _| arm! {tbz x(0), #0, label(offset)});
            self.branch("@epilogue");
            self.set_label(&l1);
        }

        let l = self.a.create_label();

        if is_else {
            // run the else-clasue if
            // 1. the lanes are not coincidental (x0 == 1), or,
            // 2. the lanes are coincidental but non-zero (x0 == 0, x1 == 1, x2 == 1).
            self.emit(arm! {orn x(0), x(0), x(1)});
            self.jump(&l, 0, |offset, _| arm! {tbnz x(0), #0, label(offset)});
        } else {
            // run the then-clasue if
            // 1. the lanes are not coincidental (x0 == 1), or,
            // 2. the lanes are coincidental but zero (x0 == 0, x1 == 0, x2 == 0).
            self.emit(arm! {orr x(0), x(0), x(1)});
            self.jump(&l, 0, |offset, _| arm! {tbnz x(0), #0, label(offset)});
        }

        self.branch(label);
        self.set_label(&l);
    }

    fn fuse_load_math(&mut self) {}

    //***********************************

    fn fmov(&mut self, dst: Reg, s1: Reg) {
        if dst == s1 {
            return;
        }

        self.emit(arm! {fmov q(ϕ(dst)), q(ϕ(s1))});
        //self.emit(arm! {orr v(ϕ(dst)).8b, v(ϕ(s1)).8b, v(ϕ(s1)).8b});
    }

    fn fxchg(&mut self, s1: Reg, s2: Reg) {
        self.emit(arm! {eor v(ϕ(s1)).16b, v(ϕ(s1)).16b, v(ϕ(s2)).16b});
        self.emit(arm! {eor v(ϕ(s2)).16b, v(ϕ(s1)).16b, v(ϕ(s2)).16b});
        self.emit(arm! {eor v(ϕ(s1)).16b, v(ϕ(s1)).16b, v(ϕ(s2)).16b});
    }

    fn load_const(&mut self, dst: Reg, idx: u32) {
        // the pool's 16-byte entries hold the double twice: one load fills both lanes
        load_q_from_mem(&mut self.a, ϕ(dst), CONSTS, idx);
    }

    fn load_mem(&mut self, dst: Reg, idx: u32) {
        load_q_from_mem(&mut self.a, ϕ(dst), MEM, idx);
    }

    fn save_mem(&mut self, dst: Reg, idx: u32) {
        save_q_to_mem(&mut self.a, ϕ(dst), MEM, idx);
    }

    fn save_mem_result(&mut self, idx: u32) {
        self.save_mem(Reg::Ret, idx);
    }

    fn load_param(&mut self, dst: Reg, idx: u32) {
        if matches!(self.config.kernel_type(), KernelType::RowFirst) {
            load_q_from_mem(&mut self.a, ϕ(dst), PARAMS, idx);
        } else {
            load_d_from_mem(&mut self.a, ϕ(dst), PARAMS, idx);
            self.emit(arm! {dup q(ϕ(dst)), q(ϕ(dst))[0]});
        }
    }

    fn load_stack(&mut self, dst: Reg, idx: u32) {
        load_q_from_mem(&mut self.a, ϕ(dst), STACK, idx);
    }

    fn save_stack(&mut self, dst: Reg, idx: u32) {
        save_q_to_mem(&mut self.a, ϕ(dst), STACK, idx);
    }

    fn load_mem_complex(&mut self, xd: Reg, yd: Reg, idx: u32) {
        load_paired_q_from_mem(&mut self.a, ϕ(xd), ϕ(yd), MEM, idx);
    }

    fn save_mem_complex(&mut self, xs: Reg, ys: Reg, idx: u32) {
        save_paired_q_to_mem(&mut self.a, ϕ(xs), ϕ(ys), MEM, idx);
    }

    fn load_param_complex(&mut self, xd: Reg, yd: Reg, idx: u32) {
        if matches!(self.config.kernel_type(), KernelType::RowFirst) {
            load_paired_q_from_mem(&mut self.a, ϕ(xd), ϕ(yd), PARAMS, idx);
        } else {
            self.load_param(xd, idx);
            self.load_param(yd, idx + 1);
        }
    }

    fn load_stack_complex(&mut self, xd: Reg, yd: Reg, idx: u32) {
        load_paired_q_from_mem(&mut self.a, ϕ(xd), ϕ(yd), STACK, idx);
    }

    fn save_stack_complex(&mut self, xs: Reg, ys: Reg, idx: u32) {
        save_paired_q_to_mem(&mut self.a, ϕ(xs), ϕ(ys), STACK, idx);
    }

    fn save_stack_result(&mut self, idx: u32) {
        self.save_stack(Reg::Ret, idx);
    }

    fn load_args(&mut self, locs: Vec<Loc>, ultra: bool) {
        load_args_helper(
            &mut self.a,
            &self.config,
            &locs[..],
            ultra,
            32,
            |a, src, dst| {
                load_q_from_loc(a, 0, src);
                save_q_to_loc(a, 0, dst);
            },
            |a, arg, src| {
                load_q_from_loc(a, arg, src);
            },
        );
    }

    fn save_args(&mut self, num_args: u8, ultra: bool) {
        self.save_args_from(0, num_args, ultra)
    }

    fn save_args_from(&mut self, first: u8, num_args: u8, ultra: bool) {
        save_args_helper(
            &mut self.a,
            &self.config,
            first,
            num_args,
            ultra,
            32,
            |a, arg| {
                emit(a, arm! {ldr q(arg), [x(STACK), x(8), lsl #4]});
            },
            |a, arg, dst| {
                save_q_to_loc(a, arg, dst);
            },
        );
    }

    fn load_args_complex(&mut self, locs: Vec<Loc>, ultra: bool) {
        load_args_helper(
            &mut self.a,
            &self.config,
            &locs[..],
            ultra,
            16,
            |a, src, dst| {
                load_paired_q_from_loc(a, 0, 1, src);
                save_paired_q_to_loc(a, 0, 1, dst);
            },
            |a, arg, src| {
                load_paired_q_from_loc(a, 2 * arg, 2 * arg + 1, src);
            },
        );
    }

    fn save_args_complex(&mut self, num_args: u8, ultra: bool) {
        self.save_args_complex_from(0, num_args, ultra)
    }

    fn save_args_complex_from(&mut self, first: u8, num_args: u8, ultra: bool) {
        save_args_helper(
            &mut self.a,
            &self.config,
            first,
            num_args,
            ultra,
            16,
            |a, arg| {
                emit(a, arm! {ldr q(2*arg), [x(STACK), x(8), lsl #4]});
                emit(a, arm! {add x(8), x(8), #1});
                emit(a, arm! {ldr q(2*arg+1), [x(STACK), x(8), lsl #4]});
            },
            |a, arg, dst| {
                save_paired_q_to_loc(a, 2 * arg, 2 * arg + 1, dst);
            },
        );
    }

    fn neg(&mut self, dst: Reg, s1: Reg) {
        self.emit(arm! {fneg q(ϕ(dst)), q(ϕ(s1))});
    }

    fn sign(&mut self, dst: Reg, s1: Reg) {
        // distinct logical registers can share a physical one (`Reg::Left`/`Reg::Ret`,
        // `Reg::Temp`/`Reg::Right`): the constant must not overwrite `s1`
        if dst != s1 {
            assert!(
                ϕ(dst) != ϕ(s1),
                "sign: the destination shares a register with the source"
            );
            self.emit(arm! {fmov q(ϕ(dst)), #0.0});
            self.emit(arm! {fneg q(ϕ(dst)), q(ϕ(dst))});
            self.and(dst, s1, dst);
        } else if dst != Reg::Temp {
            assert!(
                ϕ(s1) != ϕ(Reg::Temp),
                "sign: the source shares a register with Reg::Temp"
            );
            self.emit(arm! {fmov q(ϕ(Reg::Temp)), #0.0});
            self.emit(arm! {fneg q(ϕ(Reg::Temp)), q(ϕ(Reg::Temp))});
            self.and(dst, s1, Reg::Temp);
        } else {
            panic!("no scratch register available")
        }
    }

    fn abs(&mut self, dst: Reg, s1: Reg) {
        self.emit(arm! {fabs q(ϕ(dst)), q(ϕ(s1))});
    }

    fn abs2(&mut self, dst: Reg, s1: Reg) {
        self.times(dst, s1, s1);
    }

    fn times_i(&mut self, _dst: Reg, _s1: Reg) {}

    fn times_neg_i(&mut self, _dst: Reg, _s1: Reg) {}

    fn root(&mut self, dst: Reg, s1: Reg) {
        self.emit(arm! {fsqrt q(ϕ(dst)), q(ϕ(s1))});
    }

    fn real_root(&mut self, dst: Reg, s1: Reg) {
        self.root(dst, s1);
    }

    fn recip(&mut self, dst: Reg, s1: Reg) {
        // distinct logical registers can share a physical one (`Reg::Left`/`Reg::Ret`,
        // `Reg::Temp`/`Reg::Right`): the constant must not overwrite `s1`
        if dst != s1 {
            assert!(
                ϕ(dst) != ϕ(s1),
                "recip: the destination shares a register with the source"
            );
            self.emit(arm! {fmov q(ϕ(dst)), #1.0});
            self.emit(arm! {fdiv q(ϕ(dst)), q(ϕ(dst)), q(ϕ(s1))});
        } else if dst != Reg::Temp {
            assert!(
                ϕ(s1) != ϕ(Reg::Temp),
                "recip: the source shares a register with Reg::Temp"
            );
            self.emit(arm! {fmov q(TEMP), #1.0});
            self.emit(arm! {fdiv q(ϕ(dst)), q(TEMP), q(ϕ(s1))});
        } else {
            panic!("no scratch register available")
        }
    }

    fn half(&mut self, dst: Reg, s1: Reg) {
        // distinct logical registers can share a physical one (`Reg::Left`/`Reg::Ret`,
        // `Reg::Temp`/`Reg::Right`): the constant must not overwrite `s1`
        if dst != s1 {
            assert!(
                ϕ(dst) != ϕ(s1),
                "half: the destination shares a register with the source"
            );
            self.emit(arm! {fmov q(ϕ(dst)), #0.5});
            self.emit(arm! {fmul q(ϕ(dst)), q(ϕ(s1)), q(ϕ(dst))});
        } else if dst != Reg::Temp {
            assert!(
                ϕ(s1) != ϕ(Reg::Temp),
                "half: the source shares a register with Reg::Temp"
            );
            self.emit(arm! {fmov q(TEMP), #0.5});
            self.emit(arm! {fmul q(ϕ(dst)), q(ϕ(s1)), q(TEMP)});
        } else {
            panic!("no scratch register available")
        }
    }

    fn round(&mut self, dst: Reg, s1: Reg) {
        self.emit(arm! {frinti q(ϕ(dst)), q(ϕ(s1))});
    }

    fn floor(&mut self, dst: Reg, s1: Reg) {
        self.emit(arm! {frintm q(ϕ(dst)), q(ϕ(s1))});
    }

    fn ceiling(&mut self, dst: Reg, s1: Reg) {
        self.emit(arm! {frintp q(ϕ(dst)), q(ϕ(s1))});
    }

    fn trunc(&mut self, dst: Reg, s1: Reg) {
        self.emit(arm! {frintz q(ϕ(dst)), q(ϕ(s1))});
    }

    fn frac(&mut self, dst: Reg, s1: Reg) {
        self.floor(Reg::Temp, s1);
        self.minus(dst, s1, Reg::Temp);
    }

    fn pow2i(&mut self, dst: Reg, s1: Reg) {
        self.exponent.pow2i(&mut self.a, ϕ(dst), ϕ(s1), true);
    }

    fn getexp(&mut self, dst: Reg, s1: Reg) {
        self.exponent.getexp(&mut self.a, ϕ(dst), ϕ(s1), true);
    }

    fn getmant(&mut self, dst: Reg, s1: Reg) {
        self.exponent.getmant(&mut self.a, ϕ(dst), ϕ(s1), true);
    }

    fn plus(&mut self, dst: Reg, s1: Reg, s2: Reg) {
        self.emit(arm! {fadd q(ϕ(dst)), q(ϕ(s1)), q(ϕ(s2))});
    }

    fn minus(&mut self, dst: Reg, s1: Reg, s2: Reg) {
        self.emit(arm! {fsub q(ϕ(dst)), q(ϕ(s1)), q(ϕ(s2))});
    }

    fn times(&mut self, dst: Reg, s1: Reg, s2: Reg) {
        self.emit(arm! {fmul q(ϕ(dst)), q(ϕ(s1)), q(ϕ(s2))});
    }

    fn divide(&mut self, dst: Reg, s1: Reg, s2: Reg) {
        self.emit(arm! {fdiv q(ϕ(dst)), q(ϕ(s1)), q(ϕ(s2))});
    }

    fn times_complex(&mut self, xd: Reg, yd: Reg, x1: Reg, y1: Reg, x2: Reg, y2: Reg) -> bool {
        let xt = Reg::Gen(2);
        let yt = Reg::Gen(3);
        // Aliasing is decided on the physical registers: distinct logical registers share one
        // (`Reg::Ret` and `Reg::Left` are v0, `Reg::Temp` and `Reg::Right` v1), e.g.
        // `(%l + %t*im) := (%$ + %t*im) Times (..)` after the peephole optimizer.
        let sources = [ϕ(x1), ϕ(y1), ϕ(x2), ϕ(y2)];

        if !sources.contains(&ϕ(xd)) && !sources.contains(&ϕ(yd)) {
            self.times(xd, x1, x2); // xt := x1 * x2
            self.emit(arm! {fmls q(ϕ(xd)), q(ϕ(y1)), q(ϕ(y2))}); // xt := x1 * x2 - y1 * y2
            self.times(yd, x1, y2); // yt := x1 * y2
            self.emit(arm! {fmla q(ϕ(yd)), q(ϕ(x2)), q(ϕ(y1))}); // xt := x1 * y2 + x2 * y1
        } else {
            self.times(xt, x1, x2); // xt := x1 * x2
            self.emit(arm! {fmls q(ϕ(xt)), q(ϕ(y1)), q(ϕ(y2))}); // xt := x1 * x2 - y1 * y2
            self.times(yt, x1, y2); // yt := x1 * y2
            self.emit(arm! {fmla q(ϕ(yt)), q(ϕ(x2)), q(ϕ(y1))}); // xt := x1 * y2 + x2 * y1
            self.fmov(xd, xt);
            self.fmov(yd, yt);
        }

        true
    }

    fn divide_complex(&mut self, xd: Reg, yd: Reg, x1: Reg, y1: Reg, x2: Reg, y2: Reg) -> bool {
        let xt = Reg::Gen(2);
        let yt = Reg::Gen(3);
        let t = Reg::Temp;

        self.times(xt, x1, x2);
        self.emit(arm! {fmla q(ϕ(xt)), q(ϕ(y1)), q(ϕ(y2))}); // xt := x1 * x2 + y1 * y2
        self.times(yt, x2, y1);
        self.emit(arm! {fmls q(ϕ(yt)), q(ϕ(x1)), q(ϕ(y2))}); // yt := x2 * y1 - x1 * y2
        self.times(t, x2, x2);
        self.emit(arm! {fmla q(ϕ(t)), q(ϕ(y2)), q(ϕ(y2))}); // t := x2 * x2 + y2 * y2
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

    fn min(&mut self, dst: Reg, s1: Reg, s2: Reg) {
        // not fmin, whose rules for a NaN and for zeros differ
        let mask = if ϕ(dst) != ϕ(s1) && ϕ(dst) != ϕ(s2) {
            dst
        } else {
            Reg::Temp
        };
        self.lt(mask, s1, s2);
        self.select(dst, mask, s1, s2);
    }

    fn max(&mut self, dst: Reg, s1: Reg, s2: Reg) {
        // not fmax, whose rules for a NaN and for zeros differ
        let mask = if ϕ(dst) != ϕ(s1) && ϕ(dst) != ϕ(s2) {
            dst
        } else {
            Reg::Temp
        };
        self.lt(mask, s2, s1);
        self.select(dst, mask, s1, s2);
    }

    fn gt(&mut self, dst: Reg, s1: Reg, s2: Reg) {
        self.emit(arm! {fcmgt q(ϕ(dst)), q(ϕ(s1)), q(ϕ(s2))});
    }

    fn geq(&mut self, dst: Reg, s1: Reg, s2: Reg) {
        self.emit(arm! {fcmge q(ϕ(dst)), q(ϕ(s1)), q(ϕ(s2))});
    }

    fn lt(&mut self, dst: Reg, s1: Reg, s2: Reg) {
        self.emit(arm! {fcmlt q(ϕ(dst)), q(ϕ(s1)), q(ϕ(s2))});
    }

    fn leq(&mut self, dst: Reg, s1: Reg, s2: Reg) {
        self.emit(arm! {fcmle q(ϕ(dst)), q(ϕ(s1)), q(ϕ(s2))});
    }

    fn eq(&mut self, dst: Reg, s1: Reg, s2: Reg) {
        self.emit(arm! {fcmeq q(ϕ(dst)), q(ϕ(s1)), q(ϕ(s2))});
    }

    fn neq(&mut self, dst: Reg, s1: Reg, s2: Reg) {
        self.emit(arm! {fcmeq q(ϕ(dst)), q(ϕ(s1)), q(ϕ(s2))});
        self.emit(arm! {not v(ϕ(dst)).16b, v(ϕ(dst)).16b});
    }

    fn and(&mut self, dst: Reg, s1: Reg, s2: Reg) {
        self.emit(arm! {and v(ϕ(dst)).16b, v(ϕ(s1)).16b, v(ϕ(s2)).16b});
    }

    fn andnot(&mut self, dst: Reg, s1: Reg, s2: Reg) {
        // !s1 & s2, as `BinOp::AndNot` and x86's andnpd; bic is vn & !vm
        self.emit(arm! {bic v(ϕ(dst)).16b, v(ϕ(s2)).16b, v(ϕ(s1)).16b});
    }

    fn or(&mut self, dst: Reg, s1: Reg, s2: Reg) {
        self.emit(arm! {orr v(ϕ(dst)).16b, v(ϕ(s1)).16b, v(ϕ(s2)).16b});
    }

    fn xor(&mut self, dst: Reg, s1: Reg, s2: Reg) {
        if s1 == s2 {
            self.emit(arm! {movi q(ϕ(dst)), #0});
        } else {
            self.emit(arm! {eor v(ϕ(dst)).16b, v(ϕ(s1)).16b, v(ϕ(s2)).16b});
        }
    }

    fn not(&mut self, dst: Reg, s1: Reg) {
        self.emit(arm! {not v(ϕ(dst)).16b, v(ϕ(s1)).16b});
    }

    fn fused_mul_add(&mut self, dst: Reg, s1: Reg, s2: Reg, s3: Reg) {
        if dst == s3 {
            self.emit(arm! {fmla q(ϕ(dst)), q(ϕ(s1)), q(ϕ(s2))});
        } else if s1 != dst && s2 != dst {
            // `fmov` writes `dst` before `s1` and `s2` are read (`Reg::Left`/`Reg::Ret` are v0)
            assert!(
                ϕ(dst) == ϕ(s3) || (ϕ(dst) != ϕ(s1) && ϕ(dst) != ϕ(s2)),
                "fused op: the destination shares a register with a source"
            );
            self.emit(arm! {fmov q(ϕ(dst)), q(ϕ(s3))});
            self.emit(arm! {fmla q(ϕ(dst)), q(ϕ(s1)), q(ϕ(s2))});
        } else {
            // the scratch register T0 (v29): `Reg::Temp` and the `Gen` registers may hold live values
            self.emit(arm! {fmov q(T0), q(ϕ(s3))});
            self.emit(arm! {fmla q(T0), q(ϕ(s1)), q(ϕ(s2))});
            self.emit(arm! {fmov q(ϕ(dst)), q(T0)});
        }
    }

    // fused_mul_sub is s1 * s2 - s3, corresponding to fnmsub in aarch64
    // and vmsub... in amd64
    fn fused_mul_sub(&mut self, dst: Reg, s1: Reg, s2: Reg, s3: Reg) {
        if s1 != dst && s2 != dst {
            // `fneg` writes `dst` before `s1` and `s2` are read (`Reg::Left`/`Reg::Ret` are v0)
            assert!(
                ϕ(dst) != ϕ(s1) && ϕ(dst) != ϕ(s2),
                "fused op: the destination shares a register with a source"
            );
            self.emit(arm! {fneg q(ϕ(dst)), q(ϕ(s3))});
            self.emit(arm! {fmla q(ϕ(dst)), q(ϕ(s1)), q(ϕ(s2))});
        } else {
            // the scratch register T0 (v29): `Reg::Temp` and the `Gen` registers may hold live values
            self.emit(arm! {fneg q(T0), q(ϕ(s3))});
            self.emit(arm! {fmla q(T0), q(ϕ(s1)), q(ϕ(s2))});
            self.emit(arm! {fmov q(ϕ(dst)), q(T0)});
        }
    }

    // fused_neg_mul_add is s3 - s1 * s2, corresponding to fmsub in aarch64
    // and vnmadd... in amd64
    fn fused_neg_mul_add(&mut self, dst: Reg, s1: Reg, s2: Reg, s3: Reg) {
        if dst == s3 {
            self.emit(arm! {fmls q(ϕ(dst)), q(ϕ(s1)), q(ϕ(s2))});
        } else if s1 != dst && s2 != dst {
            // `fmov` writes `dst` before `s1` and `s2` are read (`Reg::Left`/`Reg::Ret` are v0)
            assert!(
                ϕ(dst) == ϕ(s3) || (ϕ(dst) != ϕ(s1) && ϕ(dst) != ϕ(s2)),
                "fused op: the destination shares a register with a source"
            );
            self.emit(arm! {fmov q(ϕ(dst)), q(ϕ(s3))});
            self.emit(arm! {fmls q(ϕ(dst)), q(ϕ(s1)), q(ϕ(s2))});
        } else {
            // the scratch register T0 (v29): `Reg::Temp` and the `Gen` registers may hold live values
            self.emit(arm! {fmov q(T0), q(ϕ(s3))});
            self.emit(arm! {fmls q(T0), q(ϕ(s1)), q(ϕ(s2))});
            self.emit(arm! {fmov q(ϕ(dst)), q(T0)});
        }
    }

    // fused_neg_mul_sub is -s3 - s1 * s2, corresponding to fnmadd in aarch64
    // and vnmsub... in amd64
    fn fused_neg_mul_sub(&mut self, dst: Reg, s1: Reg, s2: Reg, s3: Reg) {
        if s1 != dst && s2 != dst {
            // `fneg` writes `dst` before `s1` and `s2` are read (`Reg::Left`/`Reg::Ret` are v0)
            assert!(
                ϕ(dst) != ϕ(s1) && ϕ(dst) != ϕ(s2),
                "fused op: the destination shares a register with a source"
            );
            self.emit(arm! {fneg q(ϕ(dst)), q(ϕ(s3))});
            self.emit(arm! {fmls q(ϕ(dst)), q(ϕ(s1)), q(ϕ(s2))});
        } else {
            // the scratch register T0 (v29): `Reg::Temp` and the `Gen` registers may hold live values
            self.emit(arm! {fneg q(T0), q(ϕ(s3))});
            self.emit(arm! {fmls q(T0), q(ϕ(s1)), q(ϕ(s2))});
            self.emit(arm! {fmov q(ϕ(dst)), q(T0)});
        }
    }

    fn set_count_consts(&mut self, count: usize) {
        self.exponent.first = count;
    }

    fn add_consts(&mut self, consts: &[f64]) {
        self.align();
        add_consts(&mut self.a, &self.exponent.pool(consts), 16);
    }

    fn add_func(&mut self, op: &str, f: Func) {
        add_func(&mut self.a, op, f);
    }

    fn call(&mut self, op: &str, num_args: usize) -> Result<()> {
        if self.config.is_external_func(op) {
            return self.call_external(op, num_args);
        }

        let label = format!("_func_{}_", op);
        load_long(&mut self.a, CALL, &label);

        match num_args {
            1 => {
                // self.emit(arm! {sub sp, sp, #16});
                self.emit(arm! {str q(0), [x(STACK), #0]});

                self.emit(arm! {blr x(CALL)});
                self.emit(arm! {str d(0), [x(STACK), #0]});

                self.emit(arm! {ldr d(0), [x(STACK), #8]});
                self.emit(arm! {blr x(CALL)});
                self.emit(arm! {str d(0), [x(STACK), #8]});

                self.emit(arm! {ldr q(0), [x(STACK), #0]});
            }
            2 => {
                self.emit(arm! {str q(0), [x(STACK), #0]});
                self.emit(arm! {str q(1), [x(STACK), #16]});

                self.emit(arm! {blr x(CALL)});
                self.emit(arm! {str d(0), [x(STACK), #0]});

                self.emit(arm! {ldr d(0), [x(STACK), #8]});
                self.emit(arm! {ldr d(1), [x(STACK), #24]});
                self.emit(arm! {blr x(CALL)});
                self.emit(arm! {str d(0), [x(STACK), #8]});

                self.emit(arm! {ldr q(0), [x(STACK), #0]});
            }
            _ => return Err(anyhow!("invalid number of arguments")),
        }

        Ok(())
    }

    fn call_complex(&mut self, op: &str, num_args: usize) -> Result<()> {
        let label = format!("_func_{}_", op);
        //self.a
        //    .jump(&label, 0, |offset, _code| arm! {ldr x(0), label(offset)});

        self.jump_abs(&label, (self.ip() & 0xfffff000) as u32, |offset, pg| {
            arm! {adrp x(CALL), label((offset - pg as i32) as u32)}
        });

        self.jump_abs(
            &label,
            0,
            |offset, _| arm! {ldr x(CALL), [x(CALL), #offset & 0x0fff]},
        );

        match num_args {
            1 => {
                self.emit(arm! {str q(0), [x(STACK), #0]});
                self.emit(arm! {str q(1), [x(STACK), #16]});

                self.emit(arm! {add x(0), x(STACK), #32});
                self.emit(arm! {blr x(CALL)});
                self.emit(arm! {ldr d(0), [x(STACK), #32]});
                self.emit(arm! {ldr d(1), [x(STACK), #40]});
                self.emit(arm! {str d(0), [x(STACK), #0]});
                self.emit(arm! {str d(1), [x(STACK), #16]});

                self.emit(arm! {ldr d(0), [x(STACK), #8]});
                self.emit(arm! {ldr d(1), [x(STACK), #24]});
                self.emit(arm! {add x(0), x(STACK), #32});
                self.emit(arm! {blr x(CALL)});
                self.emit(arm! {ldr d(0), [x(STACK), #32]});
                self.emit(arm! {ldr d(1), [x(STACK), #40]});
                self.emit(arm! {str d(0), [x(STACK), #8]});
                self.emit(arm! {str d(1), [x(STACK), #24]});

                self.emit(arm! {ldr q(0), [x(STACK), #0]});
                self.emit(arm! {ldr q(1), [x(STACK), #16]});
            }
            2 => {
                self.emit(arm! {str q(0), [x(STACK), #0]});
                self.emit(arm! {str q(1), [x(STACK), #16]});
                self.emit(arm! {str q(2), [x(STACK), #32]});
                self.emit(arm! {str q(3), [x(STACK), #48]});

                self.emit(arm! {str d(2), [x(STACK), #64]});
                self.emit(arm! {str d(3), [x(STACK), #72]});
                self.emit(arm! {add x(0), x(STACK), #64});
                self.emit(arm! {blr x(CALL)});
                self.emit(arm! {ldr d(0), [x(STACK), #64]});
                self.emit(arm! {ldr d(1), [x(STACK), #72]});
                self.emit(arm! {str d(0), [x(STACK), #0]});
                self.emit(arm! {str d(1), [x(STACK), #16]});

                self.emit(arm! {ldr d(0), [x(STACK), #8]});
                self.emit(arm! {ldr d(1), [x(STACK), #24]});
                self.emit(arm! {ldr d(2), [x(STACK), #40]});
                self.emit(arm! {ldr d(3), [x(STACK), #56]});
                self.emit(arm! {str d(2), [x(STACK), #64]});
                self.emit(arm! {str d(3), [x(STACK), #72]});
                self.emit(arm! {add x(0), x(STACK), #64});
                self.emit(arm! {blr x(CALL)});
                self.emit(arm! {ldr d(0), [x(STACK), #64]});
                self.emit(arm! {ldr d(1), [x(STACK), #72]});
                self.emit(arm! {str d(0), [x(STACK), #8]});
                self.emit(arm! {str d(1), [x(STACK), #24]});

                self.emit(arm! {ldr q(0), [x(STACK), #0]});
                self.emit(arm! {ldr q(1), [x(STACK), #16]});
            }
            _ => return Err(anyhow!("invalid number of arguments")),
        }

        Ok(())
    }

    fn ret(&mut self) {
        self.emit(arm! {ret});
    }

    fn call_funclet(&mut self, label: &str) {
        call_funclet(&mut self.a, label);
    }

    fn call_funclet_from_body(&mut self, label: &str) {
        call_funclet_from_body(&mut self.a, label);
    }

    fn select(&mut self, dst: Reg, cond: Reg, true_val: Reg, false_val: Reg) {
        let (d, c, t, f) = (ϕ(dst), ϕ(cond), ϕ(true_val), ϕ(false_val));

        if t == f {
            self.fmov(dst, true_val);
        } else if d == t {
            // f where the mask is not set
            self.emit(arm! {bif v(d).16b, v(f).16b, v(c).16b});
        } else if d == f {
            // t where the mask is set
            self.emit(arm! {bit v(d).16b, v(t).16b, v(c).16b});
        } else {
            self.fmov(dst, cond);
            self.emit(arm! {bsl v(d).16b, v(t).16b, v(f).16b});
        }
    }

    fn ifelse(&mut self, dst: Reg, true_val: Reg, false_val: Reg, idx: u32) {
        if true_val == false_val {
            self.fmov(dst, true_val);
        } else if dst != true_val && dst != false_val {
            self.load_stack(dst, idx);
            self.emit(arm! {bsl v(ϕ(dst)).16b, v(ϕ(true_val)).16b, v(ϕ(false_val)).16b});
        } else {
            self.load_stack(Reg::Temp, idx);
            self.emit(arm! {bsl v(TEMP).16b, v(ϕ(true_val)).16b, v(ϕ(false_val)).16b});
            self.fmov(dst, Reg::Temp);
        }
    }

    /**************************************************/

    fn prologue_fast(&mut self, _cap: usize, _count_states: usize, _count_obs: usize) {
        unreachable!()
    }

    fn epilogue_fast(
        &mut self,
        _cap: usize,
        _count_states: usize,
        _count_obs: usize,
        _idx_ret: i32,
    ) {
        unreachable!()
    }

    fn prologue_indirect(
        &mut self,
        cap: usize,
        count_states: usize,
        count_obs: usize,
        count_params: usize,
    ) {
        let regions = StackRegions::new(cap, count_states, count_obs, count_params);

        if matches!(self.config.kernel_type(), KernelType::RowFirst) {
            self.prologue_symbolica(&regions)
        } else {
            self.prologue_sympy(&regions)
        }
    }

    fn epilogue_indirect(
        &mut self,
        cap: usize,
        count_states: usize,
        count_obs: usize,
        count_params: usize,
    ) {
        let regions = StackRegions::new(cap, count_states, count_obs, count_params);

        if matches!(self.config.kernel_type(), KernelType::RowFirst) {
            self.epilogue_symbolica(&regions)
        } else {
            self.epilogue_sympy(&regions)
        }
    }

    fn save_used_registers(&mut self, used: &[Reg]) {
        for r in used {
            let phys_reg = ϕ(*r);
            if (8..=15).contains(&phys_reg) {
                self.save_stack(*r, phys_reg as u32);
            }
        }
    }

    fn load_used_registers(&mut self, used: &[Reg]) {
        self.set_label("@success");
        self.emit(arm! {eor x(0), x(0), x(0)});
        self.set_label("@epilogue");

        for r in used {
            let phys_reg = ϕ(*r);
            if (8..=15).contains(&phys_reg) {
                self.load_stack(*r, phys_reg as u32);
            }
        }
    }
}

impl ArmSimdGenerator {
    fn prologue_sympy(&mut self, regions: &StackRegions) {
        save_nonvolatile_regs(&mut self.a);

        self.emit(arm! {tst x(STATES), x(STATES)});
        self.jump("@main", 0, |offset, _| arm! {b.eq label(offset)});

        let frame_size = align_stack((regions.count_states + regions.count_obs) * REG_SIZE);
        self.sub_stack(frame_size);
        self.emit(arm! {mov x(MEM), x(SP)});
        self.emit(arm! {lsr x(IDX), x(IDX), #1}); // changing indexing from f64x2 to f64

        for i in 0..regions.count_states {
            load_x_from_mem(&mut self.a, SCRATCH2, STATES, 2 * i);
            self.emit(arm! {ldr q(0), [x(SCRATCH2), x(IDX), lsl #4]});
            save_q_to_mem(&mut self.a, 0, MEM, i);
        }

        self.set_label("@main");

        let stack_size = align_stack(regions.cap * REG_SIZE);
        allocate_stack(&mut self.a, stack_size, false);
    }

    fn epilogue_sympy(&mut self, regions: &StackRegions) {
        self.emit(arm! {tst x(STATES), x(STATES)});
        self.jump("@done", 0, |offset, _| arm! {b.eq label(offset)});

        for i in 0..regions.count_obs {
            load_x_from_mem(
                &mut self.a,
                SCRATCH2,
                STATES,
                2 * (regions.count_states + i),
            );
            load_q_from_mem(&mut self.a, 0, MEM, regions.count_states + i);
            self.emit(arm! {str q(0), [x(SCRATCH2), x(IDX), lsl #4]});
        }

        self.set_label("@done");
        load_nonvolatile_regs(&mut self.a);
        self.emit(arm! {ret});
    }

    fn prologue_symbolica(&mut self, regions: &StackRegions) {
        save_nonvolatile_regs(&mut self.a);

        self.emit(arm! {tst x(IDX), x(IDX)});
        self.jump("@main", 0, |offset, _| arm! {b.eq label(offset)});

        // Rows in the caller's order (IDX != 0: `evaluate_matrix` of f64 rows): parameter k of
        // row j is at [PARAMS + 8 (j cp + k)], and the body reads the vector of parameter k,
        // one lane per row. One parameter: the rows are the lanes, PARAMS stays. Otherwise two
        // parameters at a time: q0 = (k, k + 1) of row 0, q1 of row 1, and `zip1`/`zip2` make the
        // two vectors, stored whole (8-byte stores read back by a 16-byte load are not
        // forwarded). `@rows` to `@main` is what an f32 kernel replaces (`downgrade_f32`).
        self.set_label("@rows");
        let start = self.a.ip();
        let cp = regions.count_params;

        if cp > 1 {
            self.sub_stack(align_stack(cp * REG_SIZE));
            // x10: row 0, x11: row 1, x9: the vectors
            self.emit(arm! {mov x(SCRATCH2), x(PARAMS)});
            self.emit(arm! {mov x(PARAMS), x(SP)});

            if cp < 16 {
                self.emit(arm! {add x(SCRATCH3), x(SCRATCH2), #8 * cp});
                for k in (0..cp - 1).step_by(2) {
                    self.emit(arm! {ldr q(0), [x(SCRATCH2), #8 * k]});
                    self.emit(arm! {ldr q(1), [x(SCRATCH3), #8 * k]});
                    self.emit(arm! {zip1 q(2), q(0), q(1)});
                    self.emit(arm! {zip2 q(3), q(0), q(1)});
                    self.emit(arm! {str q(2), [x(PARAMS), #16 * k]});
                    self.emit(arm! {str q(3), [x(PARAMS), #16 * (k + 1)]});
                }
                if cp % 2 == 1 {
                    let k = cp - 1;
                    load_d_from_mem(&mut self.a, 0, SCRATCH2, k);
                    load_d_from_mem(&mut self.a, 1, SCRATCH3, k);
                    self.emit(arm! {zip1 q(0), q(0), q(1)});
                    save_q_to_mem(&mut self.a, 0, PARAMS, k);
                }
            } else {
                self.emit(arm! {movz x(COUNTER), #(8 * cp) & 0xffff});
                self.emit(arm! {movk_lsl16 x(COUNTER), #(8 * cp) >> 16});
                self.emit(arm! {add x(SCRATCH3), x(SCRATCH2), x(COUNTER)});
                self.emit(arm! {mov x(SCRATCH1), x(PARAMS)});
                self.emit(arm! {movz x(COUNTER), #(cp / 2) & 0xffff});
                self.emit(arm! {movk_lsl16 x(COUNTER), #(cp / 2) >> 16});

                self.set_label("@load");
                self.emit(arm! {ldr q(0), [x(SCRATCH2), #0]});
                self.emit(arm! {ldr q(1), [x(SCRATCH3), #0]});
                self.emit(arm! {zip1 q(2), q(0), q(1)});
                self.emit(arm! {zip2 q(3), q(0), q(1)});
                self.emit(arm! {str q(2), [x(SCRATCH1), #0]});
                self.emit(arm! {str q(3), [x(SCRATCH1), #16]});
                self.emit(arm! {add x(SCRATCH2), x(SCRATCH2), #16});
                self.emit(arm! {add x(SCRATCH3), x(SCRATCH3), #16});
                self.emit(arm! {add x(SCRATCH1), x(SCRATCH1), #32});
                self.emit(arm! {subs x(COUNTER), x(COUNTER), #1});
                self.jump("@load", 0, |offset, _| arm! {b.ne label(offset)});

                if cp % 2 == 1 {
                    self.emit(arm! {ldr d(0), [x(SCRATCH2), #0]});
                    self.emit(arm! {ldr d(1), [x(SCRATCH3), #0]});
                    self.emit(arm! {zip1 q(0), q(0), q(1)});
                    self.emit(arm! {str q(0), [x(SCRATCH1), #0]});
                }
            }
        }

        // one output: the lanes are the rows, MEM stays (the caller's)
        if regions.count_obs > 1 {
            self.sub_stack(align_stack(regions.count_obs * REG_SIZE));
            self.emit(arm! {mov x(STATES), x(MEM)});
            self.emit(arm! {mov x(MEM), x(SP)});
        }

        // room for the f32 kernel's stub
        if self.a.ip() - start < ROWS_STUB {
            self.jump("@main", 0, |offset, _| arm! {b label(offset)});
            while self.a.ip() - start < ROWS_STUB {
                self.emit(arm! {nop});
            }
        }

        self.set_label("@main");

        let stack_size = align_stack(regions.cap * REG_SIZE);
        allocate_stack(&mut self.a, stack_size, true);
    }

    fn epilogue_symbolica(&mut self, regions: &StackRegions) {
        self.emit(arm! {tst x(IDX), x(IDX)});
        self.jump("@done", 0, |offset, _| arm! {b.eq label(offset)});

        // the outputs to the caller's rows (with more than one; `@rows_out` to `@done`: see
        // `prologue_symbolica`): two at a time, `zip1`/`zip2` of the vectors of outputs i and
        // i + 1 are (i, i + 1) of rows 0 and 1; x0 holds the kernel's result
        self.set_label("@rows_out");
        let co = regions.count_obs;

        if co > 1 && co < 16 {
            self.emit(arm! {add x(SCRATCH3), x(STATES), #8 * co});
            for i in (0..co - 1).step_by(2) {
                self.emit(arm! {ldr q(0), [x(MEM), #16 * i]});
                self.emit(arm! {ldr q(1), [x(MEM), #16 * (i + 1)]});
                self.emit(arm! {zip1 q(2), q(0), q(1)});
                self.emit(arm! {zip2 q(3), q(0), q(1)});
                self.emit(arm! {str q(2), [x(STATES), #8 * i]});
                self.emit(arm! {str q(3), [x(SCRATCH3), #8 * i]});
            }
            if co % 2 == 1 {
                let i = co - 1;
                load_q_from_mem(&mut self.a, 0, MEM, i);
                self.emit(arm! {dup q(1), q(0)[1]});
                save_d_to_mem(&mut self.a, 0, STATES, i);
                save_d_to_mem(&mut self.a, 1, SCRATCH3, i);
            }
        } else if co >= 16 {
            // x10: the vectors, x9: row 0, x11: row 1
            self.emit(arm! {mov x(SCRATCH2), x(MEM)});
            self.emit(arm! {mov x(SCRATCH1), x(STATES)});
            self.emit(arm! {movz x(COUNTER), #(8 * co) & 0xffff});
            self.emit(arm! {movk_lsl16 x(COUNTER), #(8 * co) >> 16});
            self.emit(arm! {add x(SCRATCH3), x(STATES), x(COUNTER)});
            self.emit(arm! {movz x(COUNTER), #(co / 2) & 0xffff});
            self.emit(arm! {movk_lsl16 x(COUNTER), #(co / 2) >> 16});

            self.set_label("@save");
            self.emit(arm! {ldr q(0), [x(SCRATCH2), #0]});
            self.emit(arm! {ldr q(1), [x(SCRATCH2), #16]});
            self.emit(arm! {zip1 q(2), q(0), q(1)});
            self.emit(arm! {zip2 q(3), q(0), q(1)});
            self.emit(arm! {str q(2), [x(SCRATCH1), #0]});
            self.emit(arm! {str q(3), [x(SCRATCH3), #0]});
            self.emit(arm! {add x(SCRATCH2), x(SCRATCH2), #32});
            self.emit(arm! {add x(SCRATCH1), x(SCRATCH1), #16});
            self.emit(arm! {add x(SCRATCH3), x(SCRATCH3), #16});
            self.emit(arm! {subs x(COUNTER), x(COUNTER), #1});
            self.jump("@save", 0, |offset, _| arm! {b.ne label(offset)});

            if co % 2 == 1 {
                self.emit(arm! {ldr q(0), [x(SCRATCH2), #0]});
                self.emit(arm! {dup q(1), q(0)[1]});
                self.emit(arm! {str d(0), [x(SCRATCH1), #0]});
                self.emit(arm! {str d(1), [x(SCRATCH3), #0]});
            }
        }

        self.set_label("@done");
        load_nonvolatile_regs(&mut self.a);
        self.emit(arm! {ret});
    }
}
