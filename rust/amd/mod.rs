use super::code::Func;
use super::config::Config;
use super::symbol::Loc;
use super::utils::{align_stack, Reg, POW2I_MAGIC, SIGN_MANTISSA, TWO52, TWO52_1023};

mod asm;
mod f64x8;
mod fused;

#[cfg(test)]
mod tests;

use asm::Amd;

mod complex;
pub mod downgrade;
mod scalar;
mod sse;
mod vector;
mod vector_f64x8;

pub use f64x8::Prefix;

pub use complex::AmdComplexGenerator;
pub use scalar::AmdScalarGenerator;
pub use sse::AmdSSEGenerator;
pub use vector::AmdVectorF64x4Generator;
pub use vector_f64x8::AmdVectorF64x8Generator;

#[cfg(target_family = "windows")]
const ARGS: [u8; 4] = [Amd::RCX, Amd::RDX, Amd::R8, Amd::R9];

#[cfg(target_family = "unix")]
const ARGS: [u8; 4] = [Amd::RDI, Amd::RSI, Amd::RDX, Amd::RCX];

// funclet arguments in compression mode: the stack slot numbers of up to four arguments in
// each register, 16 bits each (`pack_locs`). Only volatile registers can be used, which are
// fewer on Windows (RSI and RDI are non-volatile there).
#[cfg(not(target_family = "windows"))]
const SUBROUTINE_ARGS: [u8; 8] = [
    Amd::RCX,
    Amd::RDX,
    Amd::R8,
    Amd::R9,
    Amd::RSI,
    Amd::RDI,
    Amd::R10,
    Amd::R11,
];

#[cfg(target_family = "windows")]
const SUBROUTINE_ARGS: [u8; 6] = [Amd::RCX, Amd::RDX, Amd::R8, Amd::R9, Amd::R10, Amd::R11];

/// The number of funclet arguments whose slot numbers fit in SUBROUTINE_ARGS.
const PACKED_ARGS: usize = 4 * SUBROUTINE_ARGS.len();

const RET: u8 = 0;

const MEM: u8 = Amd::R13;
const STATES: u8 = Amd::R14;
const IDX: u8 = Amd::R12; // modrm_mem does not handle R12 correctly, therefore IDX, which is not a pointer, is assigned to R12
const PARAMS: u8 = Amd::R15;
const STACK: u8 = Amd::RBX;
const SP: u8 = Amd::RSP;

fn volatile_area_size() -> u32 {
    if cfg!(target_os = "windows") {
        48 + 5 * 16
    } else {
        48
    }
}

fn save_nonvolatile_regs(amd: &mut Amd) {
    amd.a.set_label("@self");
    amd.push(Amd::RBP);
    amd.sub_rsp(volatile_area_size());
    amd.mov_mem_reg(SP, 0x00, MEM);
    amd.mov_mem_reg(SP, 0x08, STATES);
    amd.mov_mem_reg(SP, 0x10, IDX);
    amd.mov_mem_reg(SP, 0x18, PARAMS);
    amd.mov_mem_reg(SP, 0x20, STACK);
    // note that [SP + 0x28] is reserved for allocate_stack
    amd.mov(Amd::RBP, SP);

    amd.mov(MEM, ARGS[0]); // first arg = mem if direct mode, otherwise null
    amd.mov(STATES, ARGS[1]); // second arg = states+obs if indirect mode, otherwise null or arena
    amd.mov(IDX, ARGS[2]); // third arg = index if indirect mode
    amd.mov(PARAMS, ARGS[3]); // fourth arg = params
}

fn load_nonvolatile_regs(amd: &mut Amd) {
    amd.mov(SP, Amd::RBP);
    amd.mov_reg_mem(MEM, SP, 0x00);
    amd.mov_reg_mem(STATES, SP, 0x08);
    amd.mov_reg_mem(IDX, SP, 0x10);
    amd.mov_reg_mem(PARAMS, SP, 0x18);
    amd.mov_reg_mem(STACK, SP, 0x20);
    amd.add_rsp(volatile_area_size());
    amd.pop(Amd::RBP);
}

fn save_nonvolatile_regs_fast(amd: &mut Amd) {
    amd.a.set_label("@self");
    amd.push(Amd::RBP);
    amd.sub_rsp(volatile_area_size());
    amd.mov_mem_reg(SP, 0x00, MEM);
    amd.mov_mem_reg(SP, 0x08, STATES);
    amd.mov_mem_reg(SP, 0x20, STACK);
    amd.mov(Amd::RBP, SP);
}

fn load_nonvolatile_regs_fast(amd: &mut Amd) {
    amd.mov(SP, Amd::RBP);
    amd.mov_reg_mem(MEM, SP, 0x00);
    amd.mov_reg_mem(STATES, SP, 0x08);
    amd.mov_reg_mem(STACK, SP, 0x20);
    amd.add_rsp(volatile_area_size());
    amd.pop(Amd::RBP);
}

fn allocate_stack(amd: &mut Amd, size: u32, _with_arena: bool) {
    sub_rsp(amd, align_stack(size));
    amd.and_imm(SP, 0xffffffc0);
    amd.mov(STACK, SP);
}

#[cfg(target_family = "unix")]
fn sub_rsp(amd: &mut Amd, size: u32) {
    if size != 0 {
        amd.sub_rsp(size);
    }
}

#[cfg(target_family = "windows")]
fn sub_rsp(amd: &mut Amd, mut size: u32) {
    // chkstk function
    const PAGE_SIZE: u32 = 4096;

    while size > PAGE_SIZE {
        amd.sub_rsp(PAGE_SIZE);
        amd.mov_reg_mem(Amd::RAX, SP, 0);
        size -= PAGE_SIZE;
    }

    amd.sub_rsp(size);
}

/*
 * Note that there are two areas to save the registers. xmm6-xmm10 are saved in
 * the standard spill area. xmm11-xmm15 are saved in an additional area on top
 * of the stack allocated by save_nonvolatile_regs. These setup in not ideal.
 * We considered two other options but ruled them out:
 *
 * 1. Increasing SPILL_AREA to 26: this would work, but makes older sjb files
 * not compatible with the new version. In addition, it would be wasteful of
 * stack area in Linux.
 *
 * 2. Increasing SPILL_AREA to 26 on Windows, but keep it at 16 in other
 * platforms. Again, incompatible sjb files, even going forward between Linus
 * and Windows.
 */
fn save_used_registers(
    amd: &mut Amd,
    f: fn(amd: &mut Amd, rm: u8, offset: i32, reg: u8),
    used: &[Reg],
    reg_size: i32,
    ϕ: fn(r: Reg) -> u8,
) {
    if cfg!(target_family = "windows") {
        for r in used {
            let phys_reg = ϕ(*r);
            if (6..=10).contains(&phys_reg) {
                f(
                    amd,
                    STACK,
                    ((phys_reg - 6) * 2 + 6) as u32 as i32 * reg_size,
                    phys_reg,
                );
            } else if (11..=15).contains(&phys_reg) {
                f(
                    amd,
                    Amd::RBP,
                    ((phys_reg - 11) * 2 + 6) as u32 as i32 * reg_size,
                    phys_reg,
                );
            }
        }
    }
}

fn load_used_registers(
    amd: &mut Amd,
    f: fn(amd: &mut Amd, rm: u8, reg: u8, offset: i32),
    used: &[Reg],
    reg_size: i32,
    ϕ: fn(r: Reg) -> u8,
) {
    amd.a.set_label("@success");
    amd.xor(Amd::RAX, Amd::RAX);
    amd.a.set_label("@epilogue");

    if cfg!(target_family = "windows") {
        for r in used {
            let phys_reg = ϕ(*r);
            if (6..=10).contains(&phys_reg) {
                f(
                    amd,
                    phys_reg,
                    STACK,
                    ((phys_reg - 6) * 2 + 6) as u32 as i32 * reg_size,
                );
            } else if (11..=15).contains(&phys_reg) {
                f(
                    amd,
                    phys_reg,
                    Amd::RBP,
                    ((phys_reg - 11) * 2 + 6) as u32 as i32 * reg_size,
                );
            }
        }
    }
}

/*
fn add_rsp(amd: &mut Amd, size: u32) {
    if size != 0 {
        amd.add_rsp(size);
    }
}
*/

/*
 *  ϕ translates a logical register number (in Reg) to a physical
 *  register number, according to the ABI.
 */
fn ϕ(r: Reg) -> u8 {
    match r {
        Reg::Ret => 0,
        Reg::Temp => 1,
        Reg::Left => 0,
        Reg::Right => 1,
        Reg::Gen(dst) => dst + 2,
        Reg::Raw(r) => r,
        Reg::Static(..) => panic!("passing static registers to codegen"),
    }
}

fn predefined_consts(amd: &mut Amd, num_labels: usize) {
    amd.a.set_label("_minus_zero_");
    for _ in 0..num_labels {
        amd.a.append_quad((-0.0f64).to_bits());
    }

    amd.a.set_label("_not_minus_zero_");
    for _ in 0..num_labels {
        amd.a.append_quad(!(-0.0f64).to_bits());
    }

    amd.a.set_label("_one_");
    for _ in 0..num_labels {
        amd.a.append_quad(1.0f64.to_bits());
    }

    amd.a.set_label("_half_");
    for _ in 0..num_labels {
        amd.a.append_quad(0.5f64.to_bits());
    }

    amd.a.set_label("_all_ones_");
    for _ in 0..num_labels {
        amd.a.append_quad(0xffffffffffffffff);
    }

    // the constants of the exponent-field operations (`pow2i`, `getexp`, `getmant`), only if used,
    // so that other kernels do not change
    for (label, bits) in [
        ("_pow2i_magic_", POW2I_MAGIC),
        ("_two52_", TWO52),
        ("_two52_1023_", TWO52_1023),
        ("_sign_mantissa_", SIGN_MANTISSA),
    ] {
        if amd.a.is_referenced(label) {
            amd.a.set_label(label);
            for _ in 0..num_labels {
                amd.a.append_quad(bits);
            }
        }
    }
}

/// The constants of `Config::stable_math` (only emitted when it is on, so the default code
/// is unchanged): 2^-1022, the exponent mask (inf), 2^-1021, 2^1023 (the exponent mask
/// without its lowest bit, which maps inf and NaN to a finite power of two), 0.25, 2^-1024, 2 and -2.
fn stable_consts(amd: &mut Amd, num_labels: usize) {
    for (label, val) in [
        ("_stable_floor_", f64::MIN_POSITIVE),
        ("_stable_inf_", f64::INFINITY),
        (
            "_stable_floor_finite_",
            f64::from_bits(0x0020_0000_0000_0000),
        ),
        (
            "_stable_mask_finite_",
            f64::from_bits(0x7fe0_0000_0000_0000),
        ),
        ("_stable_quarter_", 0.25),
        (
            "_stable_scale_min_",
            f64::from_bits(0x0004_0000_0000_0000),
        ),
        ("_stable_two_", 2.0),
        ("_stable_minus_two_", -2.0),
    ] {
        amd.a.set_label(label);
        for _ in 0..num_labels {
            amd.a.append_quad(val.to_bits());
        }
    }
}

/*
 * fuse_load_math tries to fuse the last two instructions if
 * the last one is a math-op and the one before is a load
 * instruction. For example,
 *
 * vmovsd xmm0, [rbp + 0x1234]
 * vaddsd xmm2, xmm3, xmm0
 *
 * fuses into
 *
 * vaddsd xmm2, xmm3, [rbp + 0x1234]
 *
 */
#[allow(clippy::collapsible_if)]
fn fuse_load_math(amd: &mut Amd, last_load: usize) {
    let ip0 = last_load; // the address of the last load instruction
    let ip1 = amd.a.ip() - 4; // the address of the last math op

    if ip1 - ip0 > 10 {
        return;
    }

    let b: &mut [u8] = &mut amd.a.buf;

    // Conditions:
    //
    // the first bytes are 0xc5, i.e., VEX prefix
    // 0x10 means a load instruction (vmovsd or vmovpd)
    // `b[ip0 + 3] & 0x38 == 0` means the destination of the load istruction
    // is xmm0.
    // `b[ip1 + 3] & 0x07 == 0` means the second source of the math op
    // is xmm0.
    //
    // Note that `Node.load_math` specifically uses Reg::Ret (i.e., xmm0)
    // to signal this function it is safe to fuse the operations.
    if b[ip1] == 0xc5 && b[ip0] == 0xc5 && b[ip0 + 2] == 0x10 {
        if b[ip0 + 3] & 0x38 == 0 && b[ip1 + 3] & 0x07 == 0 {
            // if (b[ip0 + 3] & 0x38) >> 3 == b[ip1 + 3] & 0x07 {
            b[ip0 + 1] = b[ip1 + 1]; // copy VEX prefix
            b[ip0 + 2] = b[ip1 + 2]; // copy OpCode

            // Fusing ModR/M byte. Destination comes from the math op and
            // source comes the load instruction.
            b[ip0 + 3] |= b[ip1 + 3] & 0x38;

            for _ in 0..4 {
                amd.a.buf.pop().unwrap();
            }
        }
    }
}

fn add_func(amd: &mut Amd, op: &str, f: Func) {
    match &f {
        Func::Slice {
            f_scalar,
            f_simd,
            env,
            ..
        } => {
            let label = format!("_func_{}_", op);
            amd.a.set_label(label.as_str());
            amd.a.append_quad(*f_scalar as u64);

            let label = format!("_simd_{}_", op);
            amd.a.set_label(label.as_str());
            amd.a.append_quad(*f_simd as u64);

            let label = format!("_env_{}_", op);
            amd.a.set_label(label.as_str());
            amd.a.append_quad(*env as u64);
        }
        Func::App(app) => {
            if let Some(f) = app.scalar_kernel() {
                let label = format!("_func_{}_", op);
                amd.a.set_label(label.as_str());
                amd.a.append_quad(f as usize as u64);
            }

            if let Some(f) = app.simd_kernel() {
                let label = format!("_simd_{}_", op);
                amd.a.set_label(label.as_str());
                amd.a.append_quad(f as usize as u64);
            }
        }
        Func::Recursive => {}
        _ => {
            let label = format!("_func_{}_", op);
            amd.a.set_label(label.as_str());
            amd.a.append_quad(f.func_ptr());
        }
    }
}

fn load_f64_from_loc(amd: &mut Amd, r: u8, loc: Loc) {
    match loc {
        Loc::Param(idx) => amd.vmovsd_xmm_mem(r, PARAMS, (idx * 8) as i32),
        Loc::Stack(idx) => amd.vmovsd_xmm_mem(r, STACK, (idx * 8) as i32),
        Loc::Mem(idx) => amd.vmovsd_xmm_mem(r, MEM, (idx * 8) as i32),
    }
}

fn load_f64x2_from_loc(amd: &mut Amd, r: u8, loc: Loc) {
    match loc {
        Loc::Param(idx) => amd.vmovdd_xmm_mem(r, PARAMS, (idx * 8) as i32),
        Loc::Stack(idx) => amd.vmovdd_xmm_mem(r, STACK, (idx * 8) as i32),
        Loc::Mem(idx) => amd.vmovdd_xmm_mem(r, MEM, (idx * 8) as i32),
    }
}

fn load_f64x4_from_loc(amd: &mut Amd, r: u8, loc: Loc) {
    match loc {
        Loc::Param(idx) => amd.vmovpd_ymm_mem(r, PARAMS, (idx * 32) as i32),
        Loc::Stack(idx) => amd.vmovpd_ymm_mem(r, STACK, (idx * 32) as i32),
        Loc::Mem(idx) => amd.vmovpd_ymm_mem(r, MEM, (idx * 32) as i32),
    }
}

fn load_f64x8_from_loc(amd: &mut Amd, r: u8, loc: Loc) {
    match loc {
        Loc::Param(idx) => amd.vmovqd_zmm_mem(r, PARAMS, (idx * 64) as i32),
        Loc::Stack(idx) => amd.vmovqd_zmm_mem(r, STACK, (idx * 64) as i32),
        Loc::Mem(idx) => amd.vmovqd_zmm_mem(r, MEM, (idx * 64) as i32),
    }
}

fn save_f64_to_loc(amd: &mut Amd, r: u8, loc: Loc) {
    match loc {
        Loc::Param(idx) => amd.vmovsd_mem_xmm(PARAMS, (idx * 8) as i32, r),
        Loc::Stack(idx) => amd.vmovsd_mem_xmm(STACK, (idx * 8) as i32, r),
        Loc::Mem(idx) => amd.vmovsd_mem_xmm(MEM, (idx * 8) as i32, r),
    }
}

fn save_f64x2_to_loc(amd: &mut Amd, r: u8, loc: Loc) {
    match loc {
        Loc::Param(idx) => amd.vmovdd_mem_xmm(PARAMS, (idx * 8) as i32, r),
        Loc::Stack(idx) => amd.vmovdd_mem_xmm(STACK, (idx * 8) as i32, r),
        Loc::Mem(idx) => amd.vmovdd_mem_xmm(MEM, (idx * 8) as i32, r),
    }
}

fn save_f64x4_to_loc(amd: &mut Amd, r: u8, loc: Loc) {
    match loc {
        Loc::Param(idx) => amd.vmovpd_mem_ymm(PARAMS, (idx * 32) as i32, r),
        Loc::Stack(idx) => amd.vmovpd_mem_ymm(STACK, (idx * 32) as i32, r),
        Loc::Mem(idx) => amd.vmovpd_mem_ymm(MEM, (idx * 32) as i32, r),
    }
}

fn save_f64x8_to_loc(amd: &mut Amd, r: u8, loc: Loc) {
    match loc {
        Loc::Param(idx) => amd.vmovqd_mem_zmm(PARAMS, (idx * 64) as i32, r),
        Loc::Stack(idx) => amd.vmovqd_mem_zmm(STACK, (idx * 64) as i32, r),
        Loc::Mem(idx) => amd.vmovqd_mem_zmm(MEM, (idx * 64) as i32, r),
    }
}

fn pack_locs(amd: &mut Amd, locs: &[Loc]) {
    assert!(locs.len() <= PACKED_ARGS);
    // a call may pass fewer locations than the callee takes (none at all: no register to pack)
    for reg in 0..locs.len().div_ceil(4) {
        let mut a: u64 = 0;

        for i in 0..4 {
            let j = reg * 4 + i;

            if j < locs.len()
                && let Loc::Stack(idx) = locs[j] {
                    assert!(idx < 65536);
                    a |= (idx as u64 & 0xffff) << (16 * i);
                }
        }

        if a >> 32 == 0 {
            amd.mov_reg_imm32(SUBROUTINE_ARGS[reg], (a & 0xffffffff) as u32);
        } else {
            amd.movabs(SUBROUTINE_ARGS[reg], a);
        }
    }
}

fn load_args_helper<F1, F2>(
    amd: &mut Amd,
    config: &Config,
    locs: &[Loc],
    ultra: bool,
    n: usize,
    f1: F1,
    f2: F2,
) where
    F1: Fn(&mut Amd, Loc, Loc),
    F2: Fn(&mut Amd, u8, Loc),
{
    for (arg, loc) in locs.iter().enumerate() {
        if arg >= n {
            let src = *loc;
            let dst = config.location(arg as u8);
            f1(amd, src, dst)
        }
    }

    // in the ultra entry, the first `packed` arguments are passed as packed stack slot
    // numbers, and the rest of the first `n` in registers, as in the plain entry
    let packed = if ultra { n.min(PACKED_ARGS) } else { 0 };

    if packed > 0 {
        pack_locs(amd, locs.get(0..packed).unwrap_or(locs));
    }

    for (arg, loc) in locs.iter().enumerate() {
        if arg >= packed && arg < n {
            f2(amd, arg as u8, *loc)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn save_args_helper<F1, F2>(
    amd: &mut Amd,
    config: &Config,
    first: u8,
    num_args: u8,
    ultra: bool,
    n: u8,
    f1: F1,
    f2: F2,
) where
    F1: Fn(&mut Amd, u8),
    F2: Fn(&mut Amd, u8, Loc),
{
    // a lowered `SaveArgs` (`first` > 0) is the plain entry's only
    assert!(!ultra || first == 0);
    if ultra {
        // the arguments from PACKED_ARGS to `n` are already in their registers; the slot
        // numbers are taken from the low 16 bits of their register, which is then shifted to
        // the next one (2 instructions per argument, none after the last of a register)
        let packed = num_args.min(n).min(PACKED_ARGS as u8);
        for arg in 0..packed {
            let reg = SUBROUTINE_ARGS[arg as usize / 4];
            amd.movzx(Amd::RAX, reg);
            f1(amd, arg);
            if arg % 4 < 3 && arg + 1 < packed {
                amd.shr_imm(reg, 16);
            }
        }
    } else {
        for arg in first..num_args.min(n) {
            f2(amd, arg, config.location(arg))
        }
    }
}
