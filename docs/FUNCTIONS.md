# Supported Functions and Operators

## Intrinsic Operators (directly converted to machine code)

* Add (+)
* Sub (-)
* Mul (*)
* Div (/)
* Mod (%)
* And (&)
* Or (|)
* Xor (^)
* Min
* Max
* Heaviside
* sign
* Abs
* Not
* sqrt
* round
* floor
* ceiling
* LessThan (<=)
* LessThanStrict (<)
* GreaterThan (>=)
* GreaterThanStrict (>)
* Equality (==)
* Unequality (!=)
* powi (exponentiation to an integer power)
* powi_mod (modular exponentiation to an integer power)

`Min`, `Max` and `Heaviside` give the same results on every target:

* `Min(a, b)` is `a < b ? a : b` and `Max(a, b)` is `a > b ? a : b` (x86's `minsd` and `maxsd`): the second operand if
  either is a NaN or both are zeros. For complex numbers, the real parts are compared. Note that SymPy may
  reorder the arguments of `Min` and `Max`.
* `Heaviside(x, h)` is `h` if `x` is zero, 1 if `x > 0`, and 0 otherwise, also for a NaN.

## Extrinsic Functions (call to library functions)

With `inline_math = True`, the SIMD kernels compute many of these functions (`exp`, the natural and decimal logarithms, the
trigonometric and hyperbolic functions, `atan`, `atanh` and `erf`) themselves instead of calling the library; see
[Optimization](./OPTIMIZATION.md).

* sin
* cos
* tan
* csc
* sec
* cot
* sinh
* cosh
* tanh
* csch
* sech
* coth
* asin
* acos
* atan
* atan2
* asinh
* acosh
* atanh
* pow
* cbrt
* exp
* ln (the natural logarithm)
* log: the natural logarithm through the `Composer` and Symbolica (Rust or Python); the decimal
  logarithm in real SymPy and CellML models (as before; in complex ones, the natural logarithm)
* log10 (the decimal logarithm)
* expm1
* log1p
* exp2
* log2
* erf
* erfc
* gamma
* loggamma
* Si
* Ci
* Shi
* Chi

In complex programs (`dtype="complex128"`, Symbolica's complex evaluators) every function above has a
complex version except `exp2`, `log2`, `erf`, `erfc`, `gamma`, `loggamma`, `Si`, `Ci`, `Shi`, `Chi` and
`atan2`, which are real only: a complex program calling one of them fails to compile. Complex `expm1` and
`log1p` (2.29.7) stay accurate for small |z|, where `exp(z) - 1` and `log(1 + z)` cancel.

## User functions

A user function (`Defuns`: `add_unary`, `add_binary`, `add_unary_complex`, `add_binary_complex`,
`add_sliced_func`, `add_applet`) shadows the extrinsic function of the same name: a call of `erf` reaches
the user's `erf` when there is one, through every route (`Composer::append_fun`, `append_external_fun`,
Symbolica's `fun` and `external_fun`), and so does symjit's own use of `power` and `cbrt` (`x^2`, `x^(1/3)`).
The intrinsic operators above cannot be redefined: `add_sliced_func` refuses their names, and calling a
user function named like one is an error.


