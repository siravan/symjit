use anyhow::Result;

use super::code::Func;
use super::symbol::Loc;
use super::utils::Reg;

#[derive(Clone, Debug)]
pub struct StackRegions {
    pub cap: u32,
    pub count_states: u32,
    pub count_obs: u32,
    pub count_params: u32,
}

impl StackRegions {
    pub fn new(
        cap: usize,
        count_states: usize,
        count_obs: usize,
        count_params: usize,
    ) -> StackRegions {
        StackRegions {
            cap: cap as u32,
            count_states: count_states as u32,
            count_obs: count_obs as u32,
            count_params: count_params as u32,
        }
    }
}

pub enum GeneratorType {
    Unknown,
    Complexifier,
    AmdScalar(bool),
    AmdVectorF64x4(bool),
    AmdVectorF64x8(bool),
    AmdComplex,
    AmdSSE(bool),
    ArmScalar(bool),
    ArmVector(bool),
    ArmComplex,
    RiscvScalar(bool),
}

#[allow(dead_code)]
pub trait Generator {
    fn count_shadows(&self) -> u8;
    fn three_address(&self) -> bool;
    fn bytes(&mut self) -> Vec<u8>;
    fn what(&self) -> GeneratorType;

    fn seal(&mut self);
    fn align(&mut self);
    fn set_label(&mut self, label: &str);

    /// Marks where the data area (constants, function table) starts: the label `@data`, no
    /// bytes. Generators that do not emit machine code (`Complexifier`) ignore it.
    fn mark_data(&mut self) {}

    /// Marks the current point of the code with a label of the generator's own (no bytes):
    /// `@body` and `@body_end` around the replayed MIR (`Builder::compile_from_mir`), where the
    /// prologue ends and the epilogue starts (the disassembler's `body` option). Generators that do
    /// not emit machine code ignore it.
    fn mark(&mut self, _label: &str) {}

    /// The FP/vector register number of a MIR register in the machine code (the generator's `ϕ`),
    /// for the register verifier's labels (`Mir::rerun` with `Config::verify`); `None` for
    /// generators that do not emit machine code.
    fn machine_reg(&self, _r: Reg) -> Option<u8> {
        None
    }

    /// Moves the labels out (offset, name), sorted by offset, after `seal`: kept in the
    /// kernel's `MachineCode::labels`. Generators without labels return none.
    fn take_labels(&mut self) -> Vec<(usize, String)> {
        Vec::new()
    }

    fn branch(&mut self, label: &str);
    fn branch_if(&mut self, cond: Reg, label: &str, is_else: bool);

    /***********************************/
    fn fmov(&mut self, dst: Reg, s1: Reg);
    fn fxchg(&mut self, dst: Reg, s1: Reg);
    fn load_const(&mut self, dst: Reg, idx: u32);
    fn load_mem(&mut self, dst: Reg, idx: u32);
    fn save_mem(&mut self, dst: Reg, idx: u32);
    fn load_param(&mut self, dst: Reg, idx: u32);
    fn load_stack(&mut self, dst: Reg, idx: u32);
    fn save_stack(&mut self, dst: Reg, idx: u32);

    fn load_mem_complex(&mut self, xd: Reg, yd: Reg, idx: u32);
    fn save_mem_complex(&mut self, xs: Reg, ys: Reg, idx: u32);
    fn load_param_complex(&mut self, xd: Reg, yd: Reg, idx: u32);
    fn load_stack_complex(&mut self, xd: Reg, yd: Reg, idx: u32);
    fn save_stack_complex(&mut self, xs: Reg, ys: Reg, idx: u32);

    fn load_args(&mut self, locs: Vec<Loc>, ultra: bool);
    fn save_args(&mut self, num_args: u8, ultra: bool);
    fn load_args_complex(&mut self, locs: Vec<Loc>, ultra: bool);
    fn save_args_complex(&mut self, num_args: u8, ultra: bool);

    /// `SaveArgs` with `first` (`promote` in compress mode lowers the first arguments to moves from
    /// `Reg::Raw`): saves the arguments from `first` on. A generator without it can compile only
    /// MIR not lowered.
    fn save_args_from(&mut self, first: u8, num_args: u8, ultra: bool) {
        assert!(first == 0, "a lowered SaveArgs (first = {first})");
        self.save_args(num_args, ultra)
    }

    fn save_args_complex_from(&mut self, first: u8, num_args: u8, ultra: bool) {
        assert!(first == 0, "a lowered SaveArgs (first = {first})");
        self.save_args_complex(num_args, ultra)
    }

    fn save_mem_result(&mut self, idx: u32);
    fn save_stack_result(&mut self, idx: u32);

    fn neg(&mut self, dst: Reg, s1: Reg);
    fn sign(&mut self, dst: Reg, s1: Reg);
    fn abs(&mut self, dst: Reg, s1: Reg);
    fn abs2(&mut self, dst: Reg, s1: Reg);
    /// `i * s1` and `-i * s1`: complex kernels only. `Mir::times_i` emits `xor` in a real
    /// kernel, so the real generators leave these empty.
    fn times_i(&mut self, dst: Reg, s1: Reg);
    fn times_neg_i(&mut self, dst: Reg, s1: Reg);
    fn root(&mut self, dst: Reg, s1: Reg);
    fn real_root(&mut self, dst: Reg, s1: Reg);
    fn recip(&mut self, dst: Reg, s1: Reg);
    fn half(&mut self, dst: Reg, s1: Reg);

    fn round(&mut self, dst: Reg, s1: Reg);
    fn floor(&mut self, dst: Reg, s1: Reg);
    fn ceiling(&mut self, dst: Reg, s1: Reg);
    fn trunc(&mut self, dst: Reg, s1: Reg);
    fn frac(&mut self, dst: Reg, s1: Reg);

    // The exponent-field operations (`UniOp::Pow2i`, `GetExp`, `GetMant`): `utils::pow2i`,
    // `getexp` and `getmant` define their results bit for bit. Complex generators apply them to
    // the real part and return a real. They are internal (for the kernels' own MIR): no front
    // end emits them, so the MIR symjit compiles from models never holds them (only MIR loaded
    // from a hand-made file can). A generator outside symjit (`symjit::backend`) need not
    // implement them, and panics if it is given one.
    fn pow2i(&mut self, _dst: Reg, _s1: Reg) {
        panic!("this generator does not implement the exponent-field operation `pow2i`");
    }

    fn getexp(&mut self, _dst: Reg, _s1: Reg) {
        panic!("this generator does not implement the exponent-field operation `getexp`");
    }

    fn getmant(&mut self, _dst: Reg, _s1: Reg) {
        panic!("this generator does not implement the exponent-field operation `getmant`");
    }

    fn plus(&mut self, dst: Reg, s1: Reg, s2: Reg);
    fn minus(&mut self, dst: Reg, s1: Reg, s2: Reg);
    fn times(&mut self, dst: Reg, s1: Reg, s2: Reg);
    fn divide(&mut self, dst: Reg, s1: Reg, s2: Reg);

    fn times_complex(&mut self, xd: Reg, yd: Reg, x1: Reg, y1: Reg, x2: Reg, y2: Reg) -> bool;
    fn divide_complex(&mut self, xd: Reg, yd: Reg, x1: Reg, y1: Reg, x2: Reg, y2: Reg) -> bool;

    fn fuse_load_math(&mut self);
    fn support_times2(&self) -> bool;
    fn times2_loc(&mut self, d1: Reg, s1: Reg, l1: Loc, d2: Reg, s2: Reg, l2: Loc);

    fn real(&mut self, dst: Reg, s1: Reg);
    fn imaginary(&mut self, dst: Reg, s1: Reg);
    fn conjugate(&mut self, dst: Reg, s1: Reg);
    fn complex(&mut self, dst: Reg, s1: Reg, s2: Reg);

    fn gt(&mut self, dst: Reg, s1: Reg, s2: Reg);
    fn geq(&mut self, dst: Reg, s1: Reg, s2: Reg);
    fn lt(&mut self, dst: Reg, s1: Reg, s2: Reg);
    fn leq(&mut self, dst: Reg, s1: Reg, s2: Reg);
    fn eq(&mut self, dst: Reg, s1: Reg, s2: Reg);
    fn neq(&mut self, dst: Reg, s1: Reg, s2: Reg);

    fn and(&mut self, dst: Reg, s1: Reg, s2: Reg);
    fn andnot(&mut self, dst: Reg, s1: Reg, s2: Reg);
    fn or(&mut self, dst: Reg, s1: Reg, s2: Reg);
    fn xor(&mut self, dst: Reg, s1: Reg, s2: Reg);
    fn not(&mut self, dst: Reg, s1: Reg);

    fn fused_mul_add(&mut self, dst: Reg, s1: Reg, s2: Reg, s3: Reg);
    fn fused_mul_sub(&mut self, dst: Reg, s1: Reg, s2: Reg, s3: Reg);
    fn fused_neg_mul_add(&mut self, dst: Reg, s1: Reg, s2: Reg, s3: Reg);
    fn fused_neg_mul_sub(&mut self, dst: Reg, s1: Reg, s2: Reg, s3: Reg);

    fn add_consts(&mut self, consts: &[f64]);

    /// Called before the code is generated, with the number of constants `add_consts` will get
    /// after it: a generator can place constants of its own after them.
    fn set_count_consts(&mut self, _count: usize) {}
    fn add_func(&mut self, f: &str, p: Func);
    fn call(&mut self, op: &str, num_args: usize) -> Result<()>;
    fn call_complex(&mut self, op: &str, num_args: usize) -> Result<()>;

    fn call_funclet(&mut self, label: &str);

    /// A call of the funclet `label` from the main body: before every label a `Call` targets
    /// (`Mir::rerun`), so not from a funclet. AArch64 needs no link register save there (the
    /// prologue saved it). Helpers such as complexify's `@complex_root` (and the inlined math
    /// functions planned for 2.32) may come here too: a generator that treats them differently
    /// must say so in both methods.
    fn call_funclet_from_body(&mut self, label: &str) {
        self.call_funclet(label)
    }
    fn ret(&mut self);

    fn prologue_fast(&mut self, cap: usize, count_states: usize, count_obs: usize);
    fn epilogue_fast(&mut self, cap: usize, count_states: usize, count_obs: usize, idx_ret: i32);

    fn prologue_indirect(
        &mut self,
        cap: usize,
        count_states: usize,
        count_obs: usize,
        count_params: usize,
    );
    fn epilogue_indirect(
        &mut self,
        cap: usize,
        count_states: usize,
        count_obs: usize,
        count_params: usize,
    );

    fn save_used_registers(&mut self, used: &[Reg]);
    fn load_used_registers(&mut self, used: &[Reg]);

    fn ifelse(&mut self, dst: Reg, true_val: Reg, false_val: Reg, idx: u32);

    /// `s1 < s2 ? s1 : s2`, x86's `minsd`, on every target: `s2` if either is a NaN or both are zeros.
    /// In a complex generator the real parts are compared. This default uses `Reg::Temp`, which is
    /// not an operand.
    fn min(&mut self, dst: Reg, s1: Reg, s2: Reg) {
        self.lt(Reg::Temp, s1, s2);
        self.select_temp(dst, s1, s2);
    }

    /// `s1 > s2 ? s1 : s2`, x86's `maxsd` (see `min`)
    fn max(&mut self, dst: Reg, s1: Reg, s2: Reg) {
        self.lt(Reg::Temp, s2, s1);
        self.select_temp(dst, s1, s2);
    }

    /// `select` with its condition in `Reg::Temp`, for the defaults of `min` and `max`
    fn select_temp(&mut self, dst: Reg, true_val: Reg, false_val: Reg) {
        if true_val == false_val {
            self.fmov(dst, true_val);
        } else if dst != false_val {
            self.and(dst, Reg::Temp, true_val);
            self.andnot(Reg::Temp, Reg::Temp, false_val);
            self.or(dst, dst, Reg::Temp);
        } else {
            self.andnot(dst, Reg::Temp, false_val);
            self.and(Reg::Temp, Reg::Temp, true_val);
            self.or(dst, dst, Reg::Temp);
        }
    }

    /// `true_val` where the bits of `cond` are set and `false_val` where they are not. `cond` is a
    /// comparison's mask (all ones or all zeros in each lane). `dst` may be any of the operands;
    /// none of the registers is `Reg::Temp`, which this default, `f ^ ((t ^ f) & cond)`, uses.
    fn select(&mut self, dst: Reg, cond: Reg, true_val: Reg, false_val: Reg) {
        if true_val == false_val {
            self.fmov(dst, true_val);
        } else {
            self.xor(Reg::Temp, true_val, false_val);
            self.and(Reg::Temp, Reg::Temp, cond);
            self.xor(dst, Reg::Temp, false_val);
        }
    }
}
