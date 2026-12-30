# Optimization

The Rust backend supports different optimization and parallelization methods, which can be controlled using `compile_func` arguments. The options are:

* `use_simd` (default `True`): generates SIMD instructions if possible. It currently supports AVX instructions on x86-64 processors (256-bit f64x4; see also `enable_simd512`) and NEON instructions on aarch64 (128-bit f64x2). Therefore, SIMD code should improve performance up to 2-4x for certain tasks.
* `enable_simd512` (default `False`): allows using the AVX-512 (512-bit f64x8) SIMD type when available.
* `use_threads` (default `True`): use multi-threading to speed up parallel processing of array operations using [Rayon rust crate](https://docs.rs/rayon/latest/rayon/).
* `cse` (default `True`): It performs common-subexpression elimination, i.e., factoring common expressions and sub-expressions. This includes conditional selects (`Piecewise`, `join`), but not expressions inside the branches of an if/else block. Expressions of fewer than five nodes are recomputed.
* `fastmath` (default `True`): It rewrites the code to combine multiplication and addition/subtraction into various fused-multiply-add instructions.
* `fast_complex` (default `True`): It uses f64x2 SIMD instructions for complex operations in the scalar mode.
* `parallel_mul` (default `True`): It tries f64x4 SIMD instructions to convert serial to parallel complex multiplications.
* `stable_math` (default `False`): range-safe complex division, `abs`, `sqrt` and negative integer powers. A finite number divided by an infinite one is 0, so that expressions such as `1/cosh(z)` go to 0 where `cosh(z)` overflows; `sinh(z)/cosh(z)` is NaN there (use `tanh(z)`).
* `huge` (default `False`): It tries to use huge (2 MB) memory pages instead of the standard 4 KB ones (available only on Linux x86-64 machines).
* `compress` (default `False`): It compresses the compiled code to reduce the binary size by converting inlined operations to subroutine calls. In most cases, this will slow down the code and should be used only for extremely large functions where L3-cache pressure is present (compiled code size of 8-32 MB, depending on the processor). 
* `compact` (default `True`): It compacts the stack frame by reusing temporary variables. 
* `opt_level` (default 2): It accepts a value of 0, 1, 2, or 3. Broadly, the levels are parallel to -O0, -O1, -O2, and -O3 options in gcc and clang. Level-0 performs minimum amount of optimization. Level-1 does basic optimization, such as peephole optimization. Level-2 adds a better register allocator. Level-3 also turns `promote` on (see below). The default is 3 for `compile_evaluator` and `compile_composer`.
* `promote` (default `False`): register promotion: moves stack slots and inputs read more than once to free registers (`opt_level=3` implies it). The saved code stays portable between machines. With `compress`, the main body and each subroutine are promoted on their own, and the subroutines take the arguments passed in registers directly instead of saving them to the stack first.
* `dag` (default `False`): promotion by a global register allocation over the program's expression DAG: values are scheduled twice, in post-order from the outputs (Sethi-Ullman) and in the program's own order, and the shorter code is kept; registers are given by next use (inputs and constants are reloaded rather than spilled), and negations are folded into the operations where the bits stay the same. With `fastmath`, every sum or difference takes a product that nothing else uses as a fused-multiply-add, wherever the product is computed (without `dag`, only a product next to the sum is found). It is meant for small straight-line real programs (kernel fragments of a few hundred operations); a program with function calls, branches, complex numbers or `compress` gets the default promotion instead. Implies `promote`. With either option, `disassemble(f, "bytecode-wide")` lists the MIR with the registers of the AVX-512 kernel (x86-64, `enable_simd512=True`) or of the scalar and SIMD kernels (AArch64, RISC-V), and `f.dump(path, what="json-wide")` writes it as JSON (see INSPECTION.md); `bytecode` and `json` are the 14-register MIR every other kernel takes.
* `ultra` (default `False`): with `compress`, passes the arguments of the subroutines as packed stack-slot numbers, which makes the calls shorter: large kernels on x86-64 are smaller and may run faster. It is ignored by the scalar and fast-complex kernels of aarch64.
* `coroutines` (default `False`): for array inputs of very large functions, runs many points in lockstep, one segment of the code at a time, so that each segment stays in the cache.
* `verify` (default `False`): checks every compiled kernel with the register verifier; for testing (see [Inspection](./INSPECTION.md)).
* `inline_math` (default `False`): the SIMD kernel computes `exp`, `log`, `log10`, `sin`, `cos`, `tan`, `cot`, `sec`, `csc`, `sinh`, `cosh`, `tanh`, `coth`, `sech`, `csch`, `atan` and `atanh` itself, on all lanes at once, instead of calling the C library once per lane. Models with many such calls run 2 to 3.5 times as fast on x86-64 (AVX2, AVX-512) and about 1.2 times on Apple M4; on small ARM cores (Raspberry Pi 4) they are slower (0.6 times). The functions are accurate to about 1 ulp (`coth`, `sech`, `csch`: 2.3; `sinh`: 1.6), but their last digits can differ from the C library's, which the scalar kernel still calls: for single points and for the last rows of an array. `sin`, `cos`, `tan`, `cot`, `sec` and `csc` of arguments of 2^30 and more go to the C library. In complex (`complex128`) functions, a single function runs 2.3 to 4.3 times as fast on x86-64 and about 1.6 times on Apple M4, with an error of each part of the result of 2.2 ulp (`exp`), 2.4 (`log`, `log10`), 2.7 (`sin`, `cos`, `sinh`, `cosh`), 7.1 (`atan`, `atanh`) or 5.7 (the others). On the branch cuts of `atan` and `atanh` it returns the same side as without the option, whatever the sign of a zero part. Where the arguments of a call are real numbers (an imaginary part of zero in all lanes, whether or not the parameters are marked as real), the kernel computes the real function, faster and with its smaller error. Arguments with a real part of 710 or more (for `exp` 708; for `sin`, `cos`, `tan`, `cot`, `sec` and `csc`, an imaginary part; for the logarithms, `atan` and `atanh`, a part of 2^1023) also go to the C library. On x86-64 the option needs AVX and FMA; without them, and on RISC-V, which has no SIMD kernel, it has no effect. A saved file does not depend on it.
* `inline_math_all` (default `False`): the same in every kernel and the bytecode interpreter, so that all give the same bits (in complex programs, the functions do; products and quotients of complex numbers can still differ in the last digit between the kernels, as without the option). It is meant for testing: for one real value at a time the C library is usually faster. Implies `inline_math`. In a complex function that calls one of these functions, it replaces the `fast_complex` scalar kernel, and is often faster: single functions of single points or without SIMD ran 1.05 to 1.5 times as fast on x86-64 and 0.9 to 1.5 times on Apple M4 (the complex logarithm is slower there).

`compile_evaluator` and `compile_composer` have two more options:

* `direct` (default `False` for `compile_evaluator`, `True` for `compile_composer`): uses the direct translator, which needs no expression trees and accepts programs that are not in SSA form (see [Composer](./COMPOSER.md)).
* `simd_branch` (default `False` for `compile_evaluator`, `True` for `compile_composer`): allows a SIMD kernel to branch when its lanes disagree; the program has to merge the two sides itself (see [Composer](./COMPOSER.md)). When it is `False`, the points of such lanes are recomputed by the scalar kernel.

## Fast Functions

The result of different `compile` functions is a Python object, say `f`, that encapsulates the underlying compiled code. When we call `f(...)`,  `f.__call__` is called with the arguments. Then, `__call__` checks the type of arguments (scalar vs. vector), packages the inputs accordingly, calls the correct compiled routine via the respective Rust routines, and finally, formats the return values. All these actions have an overhead. The overhead is acceptable if the compiled function is large and complex, but it becomes relatively too expensive if the function is simple and lightweight. In this situation, it is faster to call the underlying compiled code directly. If the following conditions hold, it is possible to do so:

1. The output is a single **scalar** expression.
2. There are zero to eight **scalar** input arguments (only up to four in Windows).
3. There is no parameter.

In most cases, *SymJit* can automatically switch a function to a fast one. However, there are situations when using the fast function directly improves performance. For example, this applies when passing functions to Scipy integration functions (`quad`, `nquad`, `dblquad`, `tplquad`). To assist this, we can access the fast function by calling `f.fast_func()`. The result is a `ctypes.CFUNCTYPE`-generated foreign function. For example, we can rewrite the integration example of the README as

```python
import numpy as np
from scipy.integrate import nquad
from sympy import symbols, exp
from symjit import compile_func

N = 5

def integrate():
    t, x = symbols("t x")
    f = compile_func([t, x], exp(-t*x)/t**N)
    fast = f.fast_func()
    return nquad(lambda t, x: fast(t, x), [[1, np.inf], [0, np.inf]])

sol = integrate()
np.testing.assert_approx_equal(sol[0], 1/N)
```

Some points. First, we pass a lambda function to `nquad` because of the peculiarities of `nquad` (and other Scipy integration routines) concerning the expected signature of the foreign functions. We plan to generate the correct signature in a future version. Second, the lifetime of the fast function is linked to `f`. If `f` goes out of the scope and is garbage-collected, the fast function becomes invalid. Therefore, never store the resulting fast function separately from the parent `f`. Thus, in the example above, we had to add the `integrate` function to provide a scope for the fast function.

## `apply` method

The output of `compile_func` function, say `f`, mimics the behavior and signature of Sympy `lambdify` as much as possible. Whereas this works well for many standard cases, it incurs a time penalty when there are too many state variables. Specially if the input to `f` is already in an iterable or numpy array (for example, an array `y`), then when `f` is called as `f(*y)`, `y` is deconstructed first and is then converted to a numpy array by the `f` Python stub before the Rust code is called. For large `y`, this redundant step can dominate the spent time.

As a workaround, `f` has an `apply` method, which accepts one or two iterables/arrays. Its signature is `f.apply(y)` or `f.apply(y, params)`, where `y` corresponds to the state variables and `params` to optional arguments.

```python
import numpy as np
from sympy import symbols, lambdify
from symjit import compile_func

X = symbols('X[0:100]')
f = compile_func(X, sum(X))
u = np.arange(100, dtype=np.float64)

assert(f(*u) == np.float64(4950.0))
assert(f.apply(u) == np.array([4950.]))

g = lambdify(X, sum(X))
assert(g(*u) == np.float64(4950.0))
```

Note that the output of `apply` is always a numpy array.

## Callable

`scipy.LowLevelCallable` is a method to speed up certain Scipy functions by passing a compiled function. Currently, the functions using this feature are mainly doing numerical integration (e.g., `quad`, `dblquad`, `tplquad` in `scipy.integrate`) and image filtering (e.g., `generic_filter` in `scipy.ndimage`). The standard way to create a `scipy.LowLevelCallable` is by writing the function in C and compile it into a shared library. *SymJit* provides an easier option. As of version 2.5, the object returned by `compile_func` (say, `f` of type `symjit.Func`) has two helper functions that return `LowLevelCallable` objects:

* `Func.callable_quad`: returns a `LowLevelCallable` with a type signature `double (int, double *, void *)`, suitable to be passed to various integration functions (e.g., see `examples/integrate.py`).
* `Func.callable_filter`: returns a `LowLevelCallable` with a type signature `int (double *, npy_intp, double *, void *)`, suitable to be passed to image filtering functions (e.g., see `examples/filter.py`).

The following example shows how to use `callable_quad`:

```python
from scipy.integrate import quad
from sympy import symbols
from symjit import compile_func

x = symbols("x")
f = compile_func([x], x**3)
callable = f.callable_quad()
res = quad(callable, 0, 1)

assert(res[0] == 0.25)
```

As the Scipy ecosystem expands to use `LowLevelCallable` in other applications, we will add them to `Func`.

## Exponentiation to an Integer Power and Modular Exponentiation

Polynomial manipulation over various finite and infinite fields, such as &Zopf;p and &Zopf;, is the cornerstone of computer algebra systems. *SymJit* is primarily designed as a bridge between Sympy and numerical libraries (NumPy, SciPy, ...) and, as such, focuses on floating-point calculations. However, to assist with sympy integer calculations, version 2 has the capability of detecting and emitting special codes for integer exponentiation and modular exponentiation. IEEE 754 doubles can represent integers accurately up to 2**53 = 9007199254740992.

The first special form is `x**n`, where `x` is any variable or expression, and `n` is a constant integer. *SymJit* emits the corresponding code directly in the function byte stream using the exponentiation-by-squaring method. This improves performance by allowing for better register allocations.

The second special form is `x**n % p`, where `p` is any expression. Instead of calculating `x**n` first and then applying `%` (which can easily overflow), *SymJit* incorporates modular reduction at each stage of squaring. For example,

```python
from sympy import symbols
from symjit import compile_func

x = symbols("x")
f = compile_func([x], x ** 1000 % 257)
assert(f(10) == 189)
```

Note that `10**1000` cannot be represented by a double (the max double value is ~1.8*10**308). Therefore, calculating `10**1000` directly would overflow.
