use anyhow::{anyhow, Result};
use num_complex::Complex;
use std::collections::HashMap;
use std::ffi::c_void;
use std::fmt;
use std::mem::size_of;
use std::slice::{from_raw_parts, from_raw_parts_mut};
use std::sync::Arc;
use wide::{f64x2, f64x4};

type ExternalFunction<T> = Box<dyn Fn(&[T]) -> T + Send + Sync>;

use super::applet::Applet;
use super::code::{BinaryFunc, BinaryFuncCplx, Func, UnaryFunc, UnaryFuncCplx};
use super::config::SLICE_CAP;
use super::types::{ElemType, Element};

/// The closure of a sliced function, freed when the last `Defuns` holding it is dropped (shared
/// through an `Arc`: before 2.29.5 `RawBox` was `Clone`, and a cloned `Defuns` freed it twice).
#[derive(Debug)]
pub struct RawBox {
    func_ptr: *mut c_void,
    elem_type: ElemType,
}

unsafe impl Send for RawBox {}
unsafe impl Sync for RawBox {}

#[cfg(target_arch = "aarch64")]
type NativeSimd = f64x2;

#[cfg(target_arch = "x86_64")]
type NativeSimd = f64x4;

#[cfg(target_arch = "riscv64")]
type NativeSimd = f64;

pub unsafe extern "C" fn trampoline_homogenous<T>(
    env: *const c_void,
    slice_ptr: *const T,
    slice_len: usize,
    res: *mut T,
) -> bool
where
    T: Sized + Copy + Default,
{
    let closure = unsafe { &*(env as *const ExternalFunction<T>) };
    let slice = unsafe { from_raw_parts(slice_ptr, slice_len) };
    unsafe { *res = closure(slice) };
    false
}

pub unsafe extern "C" fn trampoline_call_scalar<T, F>(
    env: *const c_void,
    slice_ptr: *const T,
    slice_len: usize,
    res: *mut T,
) -> bool
where
    T: Sized + Copy + Default,
    F: Sized + Copy + Default,
{
    assert!(slice_len <= SLICE_CAP && size_of::<T>() > size_of::<F>());

    let closure = unsafe { &*(env as *const ExternalFunction<F>) };
    let mut buf = [F::default(); SLICE_CAP];
    let step = size_of::<T>() / size_of::<F>();
    let slice = unsafe { from_raw_parts(slice_ptr as *mut F, step * slice_len) };
    let res = unsafe { from_raw_parts_mut(res as *mut F, step) };

    for i in 0..step {
        for j in 0..slice_len {
            buf[j] = slice[j * step + i];
        }
        res[i] = closure(&buf[..slice_len]);
    }

    // a return value of true signals the SIMD kernel to shuffle the result.
    // For example, if T = Complex<f64x2>, at this stage `res` is
    // `x1 y1 x2 y2` but should be `x1 x2 y1 y2`.
    true
}

/// Adapt a scalar complex callback to SIMD's split real/imaginary lane layout.
/// Reinterpreting `Complex<NativeSimd>` as `[Complex<f64>]` pairs adjacent real
/// lanes, not the real and imaginary parts belonging to one sample.
unsafe extern "C" fn trampoline_call_scalar_complex(
    env: *const c_void,
    slice_ptr: *const Complex<NativeSimd>,
    slice_len: usize,
    res: *mut Complex<NativeSimd>,
) -> bool {
    assert!(slice_len <= SLICE_CAP);
    let lanes = size_of::<NativeSimd>() / size_of::<f64>();
    let closure = unsafe { &*(env as *const ExternalFunction<Complex<f64>>) };
    let slice = unsafe { from_raw_parts(slice_ptr as *const f64, 2 * lanes * slice_len) };
    let result = unsafe { from_raw_parts_mut(res as *mut f64, 2 * lanes) };
    let mut buffer = [Complex::new(0.0, 0.0); SLICE_CAP];
    for lane in 0..lanes {
        for argument in 0..slice_len {
            let offset = 2 * lanes * argument;
            buffer[argument] = Complex::new(slice[offset + lane], slice[offset + lanes + lane]);
        }
        let value = closure(&buffer[..slice_len]);
        result[lane] = value.re;
        result[lanes + lane] = value.im;
    }
    // Results already use the native SIMD layout; no assembly shuffle is needed.
    false
}

unsafe fn real<T: Element>(x: T) -> f64 {
    let p = &x as *const _ as *const f64;
    unsafe { *p }
}

unsafe fn imag<T: Element>(x: T) -> f64 {
    match T::get_type(x) {
        ElemType::RealF64(_) | ElemType::RealF64x2(_) | ElemType::RealF64x4(_) => 0.0,
        ElemType::ComplexF64(x) => x.re,
        ElemType::ComplexF64x2(x) => unsafe { real(x.re) },
        ElemType::ComplexF64x4(x) => unsafe { real(x.re) },
    }
}

pub unsafe extern "C" fn trampoline_call_simd<T, F>(
    env: *const c_void,
    slice_ptr: *const T,
    slice_len: usize,
    res: *mut T,
) -> bool
where
    T: Sized + Copy + Element,
    F: Sized + Copy + Element,
{
    assert!(slice_len <= SLICE_CAP && size_of::<T>() < size_of::<F>());

    let closure = unsafe { &*(env as *const ExternalFunction<F>) };
    let buf = [F::default(); SLICE_CAP];
    let step = size_of::<F>() / size_of::<T>();
    let slice = unsafe { from_raw_parts(slice_ptr, slice_len) };
    let p = unsafe { from_raw_parts_mut(buf.as_ptr() as *mut T, step * slice_len) };

    for j in 0..slice_len {
        for i in 0..step {
            p[j * step + i] = slice[j];
        }
    }

    let val = closure(&buf[..slice_len]);
    let res: *mut f64 = res as _;
    unsafe {
        *res = real(val);
        *res.add(1) = imag(val);
    }
    false
}

#[derive(Clone, Default)]
pub struct Defuns {
    pub funcs: HashMap<String, Func>,
    pub boxes: Vec<Arc<RawBox>>,
}

impl fmt::Debug for Defuns {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "{:?}", self.funcs)?;
        Ok(())
    }
}

impl Defuns {
    pub fn new() -> Defuns {
        Defuns {
            funcs: HashMap::new(),
            boxes: Vec::new(),
        }
    }

    /// # Safety
    /// p should points to a valid function
    ///
    pub unsafe fn add_func(&mut self, name: &str, p: *const usize, num_args: usize) {
        match num_args {
            1 => {
                let f: UnaryFunc = unsafe { std::mem::transmute(p) };
                self.funcs.insert(name.to_string(), Func::Unary(f));
            }
            2 => {
                let f: BinaryFunc = unsafe { std::mem::transmute(p) };
                self.funcs.insert(name.to_string(), Func::Binary(f));
            }
            _ => {
                panic!("only unary and binary functions are supported")
            }
        }
    }

    pub fn add_unary(&mut self, name: &str, f: UnaryFunc) {
        self.funcs.insert(name.to_string(), Func::Unary(f));
    }

    pub fn add_binary(&mut self, name: &str, f: BinaryFunc) {
        self.funcs.insert(name.to_string(), Func::Binary(f));
    }

    pub fn add_unary_complex(&mut self, name: &str, f: UnaryFuncCplx) {
        self.funcs
            .insert(format!("cplx_{}", name), Func::UnaryCplx(f));
    }

    pub fn add_binary_complex(&mut self, name: &str, f: BinaryFuncCplx) {
        self.funcs
            .insert(format!("cplx_{}", name), Func::BinaryCplx(f));
    }

    pub fn add_applet(&mut self, name: &str, app: Applet) {
        self.funcs
            .insert(name.to_string(), Func::App(Box::new(app)));
    }

    pub fn add_self(&mut self, name: &str) {
        self.funcs.insert(name.to_string(), Func::Recursive);
    }

    pub fn add_sliced_func<T>(&mut self, name: &str, closure: ExternalFunction<T>) -> Result<()>
    where
        T: Copy + Sized + Element,
    {
        // a user function shadows a built-in function of the same name, but an operator
        // (`abs`, `floor`, `min`, ...) is compiled inline and cannot be redefined
        if super::config::is_operator_name(name) {
            return Err(anyhow!(
                "`{}` is an operator of symjit and cannot be redefined by a user function",
                name
            ));
        }

        let ext = Box::new(closure);
        let env = ext.as_ref() as *const _ as *const c_void;

        let trampoline: *const c_void = match T::get_type(T::default()) {
            ElemType::RealF64(_) | ElemType::ComplexF64(_) => {
                trampoline_homogenous::<T> as *const c_void
            }
            _ => trampoline_call_simd::<f64, T> as *const c_void,
        };

        let trampoline_simd: *const c_void = match T::get_type(T::default()) {
            ElemType::RealF64(_) => trampoline_call_scalar::<NativeSimd, T> as *const c_void,
            ElemType::ComplexF64(_) => trampoline_call_scalar_complex as *const c_void,
            _ => trampoline_homogenous::<T> as *const c_void,
        };

        self.funcs.insert(
            name.to_string(),
            Func::Slice {
                f_scalar: trampoline,
                f_simd: trampoline_simd,
                env,
            },
        );

        let func_ptr = Box::into_raw(ext);

        self.boxes.push(Arc::new(RawBox {
            func_ptr: func_ptr as *mut _,
            elem_type: T::get_type(T::default()),
        }));

        Ok(())
    }

    pub fn len(&self) -> usize {
        self.funcs.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl Drop for RawBox {
    fn drop(&mut self) {
        unsafe {
            match self.elem_type {
                ElemType::RealF64(_) => {
                    let p: *mut ExternalFunction<f64> = self.func_ptr as *mut _;
                    let _: Box<ExternalFunction<f64>> = Box::from_raw(p);
                }
                ElemType::ComplexF64(_) => {
                    let p: *mut ExternalFunction<Complex<f64>> = self.func_ptr as *mut _;
                    let _: Box<ExternalFunction<Complex<f64>>> = Box::from_raw(p);
                }
                ElemType::RealF64x2(_) => {
                    let p: *mut ExternalFunction<f64x2> = self.func_ptr as *mut _;
                    let _: Box<ExternalFunction<f64x2>> = Box::from_raw(p);
                }
                ElemType::ComplexF64x2(_) => {
                    let p: *mut ExternalFunction<Complex<f64x2>> = self.func_ptr as *mut _;
                    let _: Box<ExternalFunction<Complex<f64x2>>> = Box::from_raw(p);
                }
                ElemType::RealF64x4(_) => {
                    let p: *mut ExternalFunction<f64x4> = self.func_ptr as *mut _;
                    let _: Box<ExternalFunction<f64x4>> = Box::from_raw(p);
                }
                ElemType::ComplexF64x4(_) => {
                    let p: *mut ExternalFunction<Complex<f64x4>> = self.func_ptr as *mut _;
                    let _: Box<ExternalFunction<Complex<f64x4>>> = Box::from_raw(p);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::{
        compiler::Translator, composer::Composer, config::Config, instruction::Slot,
    };
    use super::{Complex, Defuns};

    #[test]
    fn scalar_complex_callbacks_preserve_all_simd_lanes_and_tails() {
        for direct in [false, true] {
            for threads in [false, true] {
                let mut funcs = Defuns::new();
                funcs
                    .add_sliced_func(
                        "probe",
                        Box::new(|args: &[Complex<f64>]| {
                            args[0] * args[0] + Complex::new(2.0, -3.0) * args[1]
                        }),
                    )
                    .unwrap();
                let mut config = Config::default();
                config.set_complex(true);
                config.set_direct(direct);
                config.set_opt_level(2);
                config.set_defuns(funcs);
                config
                    .set_option("use_threads", if threads { "true" } else { "false" })
                    .unwrap();
                let mut translator = Translator::new(config);
                translator.set_num_params(2);
                translator
                    .append_fun(
                        &Slot::Out(0),
                        "probe",
                        &[Slot::Param(0), Slot::Param(1)],
                        false,
                    )
                    .unwrap();
                let compiled = translator.compile().unwrap();
                for rows in [1, 2, 3, 4, 5, 8, 17, 255, 256, 257] {
                    let args = (0..rows)
                        .flat_map(|i| {
                            [
                                Complex::new(i as f64 + 0.25, 2.0 * i as f64 + 0.75),
                                Complex::new(-3.0 * i as f64 + 1.25, -4.0 * i as f64 - 0.5),
                            ]
                        })
                        .collect::<Vec<_>>();
                    let expected = args
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|p| p[0] * p[0] + Complex::new(2.0, -3.0) * p[1])
                        .collect::<Vec<_>>();
                    let mut result = vec![Complex::new(0.0, 0.0); rows];
                    compiled.evaluate_matrix(&args, &mut result, rows);
                    assert_eq!(
                        result, expected,
                        "direct={direct} threads={threads} rows={rows}"
                    );
                }
            }
        }
    }
}
