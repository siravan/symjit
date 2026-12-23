use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::fmt;
use std::io::{Read, Write};

use super::config::Config;
use super::machine::MachineCode;

pub type CompiledFunc<T> = fn(*const T, *const &mut [T], usize, *const T) -> i32;

/// Stable raw descriptor for one column-first P-kernel state plane.
///
/// Unlike `&mut [T]`, this representation can describe duplicate inputs and
/// intentional input/output aliases without creating overlapping Rust
/// references. Callers remain responsible for keeping the allocation alive
/// and for synchronizing every access while a kernel is executing.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct PlaneDescriptor<T> {
    pub data: *mut T,
    pub len: usize,
}

impl<T> PlaneDescriptor<T> {
    /// Constructs a descriptor from raw allocation metadata.
    ///
    /// # Safety
    ///
    /// `data` must remain valid and suitably aligned for `len` consecutive
    /// values throughout every kernel call which receives this descriptor.
    pub const unsafe fn from_raw_parts(data: *mut T, len: usize) -> Self {
        Self { data, len }
    }
}

/// Raw-descriptor variant of a compiled kernel entry point.
///
/// The machine-code ABI is identical to [`CompiledFunc`], whose second
/// argument is already consumed as an array of `(data, len)` descriptors.
///
/// Calling the function is unsafe because the generated code dereferences
/// descriptors and parameters without validating their lifetimes, lengths,
/// alignment, alias synchronization, or mutability.
pub type CompiledPlaneFunc<T> =
    unsafe fn(*const T, *const PlaneDescriptor<T>, usize, *const T) -> i32;

pub trait Compiled<T: Sized + Copy + Default> {
    fn exec(&mut self, params: &[T]);
    fn evaluate(&mut self, args: &[T], outs: &mut [T]);
    fn evaluate_single(&mut self, args: &[T]) -> T;
    fn mem(&self) -> &[T];
    fn mem_mut(&mut self) -> &mut [T];
    fn dump(&self, name: &str);
    fn dumps(&self) -> Vec<u8>;
    fn func(&self) -> CompiledFunc<T>;
    fn support_indirect(&self) -> bool;
    fn count_lanes(&self) -> usize;
    fn as_machine(&self) -> Option<&MachineCode<T>>;
}

/// Saving and loading: the binary form (`save`, `load_with_version`: the `.sjb` file) and the JSON
/// form (`save_json`, `load_json`: the "symjit-application" file, mir/json.rs). Each part writes
/// and reads its own fields and those of its parts, in both forms. `config` supplies what neither
/// form holds (the defined functions, `Config::df`); `version` is the file's format version.
pub trait Storage: Sized {
    fn save(&self, stream: &mut impl Write) -> Result<()>;
    fn load_with_version(stream: &mut impl Read, config: &Config, version: usize) -> Result<Self>;

    /// this part as JSON (none by default: machine code has no JSON form)
    fn save_json(&self) -> Result<serde_json::Value> {
        Err(anyhow::anyhow!(
            "{} has no JSON form",
            std::any::type_name::<Self>()
        ))
    }

    /// this part from its JSON (`save_json`'s value)
    fn load_json(_value: &serde_json::Value, _config: &Config, _version: usize) -> Result<Self> {
        Err(anyhow::anyhow!(
            "{} has no JSON form",
            std::any::type_name::<Self>()
        ))
    }
}

pub fn bool_to_f64(b: bool) -> f64 {
    const T: f64 = f64::from_bits(!0);
    const F: f64 = f64::from_bits(0);
    if b {
        T
    } else {
        F
    }
}

// The exponent-field operations (`UniOp::Pow2i`, `GetExp`, `GetMant`). They are defined by the
// bit operations below, which every backend reproduces exactly, so they give the same bits on
// every input, including the ones outside their useful range.

/// 1.5 * 2^52 + 1023: adding it rounds `x` to an integer (ties to even) and leaves
/// `x + 1023` in the low bits of the mantissa.
pub const POW2I_MAGIC: u64 = 0x4338_0000_0000_03ff;
/// 2^52
pub const TWO52: u64 = 0x4330_0000_0000_0000;
/// 2^52 + 1023
pub const TWO52_1023: u64 = 0x4330_0000_0000_03ff;
/// the sign and the mantissa of a double
pub const SIGN_MANTISSA: u64 = 0x800f_ffff_ffff_ffff;
/// the exponent field of a double
pub const EXPONENT: u64 = 0x7ff0_0000_0000_0000;

/// 2^x for an integer x in [-1022, 1023]; +0.0 for x = -1023 and +inf for x = 1024. In general,
/// x + 1023 is rounded to an integer (ties to even, so halves of x go to the odd neighbor) and
/// its low 12 bits become the sign and the exponent field of the result, which is +0.0 for
/// infinities and the default NaN.
pub fn pow2i(x: f64) -> f64 {
    f64::from_bits((x + f64::from_bits(POW2I_MAGIC)).to_bits() << 52)
}

/// The exponent field of x minus 1023: floor(log2(|x|)) for normal numbers, -1023 for zeros
/// and subnormals, 1024 for infinities and NaNs.
pub fn getexp(x: f64) -> f64 {
    ((x.to_bits() << 1) >> 53) as f64 - 1023.0
}

/// x with its exponent field set to that of 1.0: the mantissa of x in [1, 2), with the sign of
/// x (+-1.0 for zeros and infinities).
pub fn getmant(x: f64) -> f64 {
    f64::from_bits((x.to_bits() & SIGN_MANTISSA) | 1.0f64.to_bits())
}

/// a * b + c rounded once, as the kernels' fused multiply-adds give it: the CPU's instruction where
/// there is one (`mul_add` calls the C library's `fma`, and MinGW's is off by an ulp for some inputs)
pub fn fma(a: f64, b: f64, c: f64) -> f64 {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("fma") {
        #[target_feature(enable = "fma")]
        fn hardware(a: f64, b: f64, c: f64) -> f64 {
            use std::arch::x86_64::*;
            _mm_cvtsd_f64(_mm_fmadd_sd(_mm_set_sd(a), _mm_set_sd(b), _mm_set_sd(c)))
        }
        return unsafe { hardware(a, b, c) };
    }
    a.mul_add(b, c)
}

/// aligns at a multiple of 32 (to cover different ABIs)
pub fn align_stack(n: u32) -> u32 {
    n + 16 - (n & 15)
}

/*****************************************/

#[derive(PartialEq)]
#[allow(unused)]
pub enum DataType {
    F32,
    F64,
}

#[derive(Copy, Clone, PartialEq, Hash, Eq, Serialize, Deserialize)]
pub enum Reg {
    Ret,
    Temp,
    Gen(u8),
    Left,
    Right,
    Static(u32),
    /// A machine register by its number (xmm/ymm/zmm r, d/q r, f r), for every generator's `ϕ`
    /// the identity: a funclet's argument i at its plain entry is `Raw(i)` (each generator's
    /// `load_args` puts it in register i; complexified, a complex argument i is the pair
    /// `Raw(2i)`, `Raw(2i + 1)`). Only read, and only by the moves that start a funclet, which
    /// `promote` makes of its `SaveArgs` (`BridgeAllocator`): it is the same register as some
    /// `Gen` or `Ret`/`Temp`, which the code after them may write.
    Raw(u8),
}

impl fmt::Debug for Reg {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Reg::Ret => write!(f, "%$"),
            Reg::Left => write!(f, "%l"),
            Reg::Right => write!(f, "%r"),
            Reg::Temp => write!(f, "%t"),
            Reg::Gen(r) => write!(f, "%{}", r),
            Reg::Static(r) => write!(f, "σ{}", r),
            Reg::Raw(r) => write!(f, "ρ{}", r),
        }
    }
}

pub fn reg(r: u8) -> Reg {
    Reg::Gen(r)
}

#[cfg(test)]
mod exponent_tests {
    // the kernels are tested in `tests/exponent_ops.rs` (through MIR JSON: no front end emits
    // the operations)
    use super::{getexp, getmant, pow2i};

    fn inputs() -> Vec<f64> {
        let mut xs = vec![
            0.0,
            -0.0,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
            5e-324,
            -2.2e-308,
            f64::MIN_POSITIVE,
            f64::MAX,
            -f64::MAX,
            1e300,
            -1e300,
            0.5,
            1.5,
            2.5,
            -0.5,
            -1.5,
            3.0e15,
            -3.0e15,
            1.25e-310,
        ];
        xs.extend((-1100..=1100).map(|k| k as f64));
        xs.extend((0..400).map(|i| (i as f64 * 0.731).sin() * 10f64.powi(i % 600 - 300)));
        xs
    }

    #[test]
    fn exponent_reference_functions() {
        for k in -1022..=1023 {
            assert_eq!(pow2i(k as f64), 2f64.powi(k), "pow2i({k})");
        }
        assert_eq!(pow2i(-1023.0).to_bits(), 0);
        assert_eq!(pow2i(1024.0), f64::INFINITY);
        assert_eq!(pow2i(2.5), 8.0); // x + 1023 is rounded, ties to even
        assert_eq!(pow2i(1.5), 2.0);
        assert_eq!(pow2i(f64::INFINITY).to_bits(), 0);
        assert_eq!(pow2i(f64::NAN).to_bits(), 0);

        for x in inputs() {
            if x.is_normal() {
                let e = getexp(x);
                assert!(
                    e.fract() == 0.0 && (-1022.0..=1023.0).contains(&e),
                    "getexp({x:e})"
                );
                assert!(
                    pow2i(e) <= x.abs() && x.abs() / 2.0 < pow2i(e),
                    "getexp({x:e})"
                );
                let m = getmant(x);
                assert!(
                    (1.0..2.0).contains(&m.abs()) && m.is_sign_negative() == x.is_sign_negative()
                );
                assert_eq!(m * pow2i(getexp(x)), x, "getmant({x:e})");
            }
        }
        assert_eq!(getexp(0.0), -1023.0);
        assert_eq!(getexp(5e-324), -1023.0);
        assert_eq!(getexp(f64::NAN), 1024.0);
        assert_eq!(getmant(-0.0), -1.0);
        assert_eq!(getmant(f64::INFINITY), 1.0);
    }
}
