//! The math library's functions, written once over a trait of operations (`Ops`): `f64` is the
//! reference implementation, and the tracer (`super::trace`) writes the fragments,
//! `rust/libm/<name>.json`. Only the tests compile this file; symjit ships the fragments.
//!
//! The code is straight-line (special cases are selects) and says itself where a multiply-add is
//! fused, so the reference and every kernel do the same IEEE operations and give the same bits (of a
//! NaN, only that it is one). Without fused multiply-adds (`amd-sse`) the reductions lose accuracy.
//!
//! The accuracy is tested at the points of `points.txt`, made with mpmath by `points.py`.

use std::f64::consts::{LOG10_E, LOG2_E, SQRT_2};

use super::super::utils;

pub trait Ops: Copy {
    /// the constant `v`
    fn lit(self, v: f64) -> Self;
    fn add(self, b: Self) -> Self;
    fn sub(self, b: Self) -> Self;
    fn mul(self, b: Self) -> Self;
    fn div(self, b: Self) -> Self;
    /// self * b + c, rounded once
    fn fma(self, b: Self, c: Self) -> Self;
    /// c - self * b, rounded once
    fn fnma(self, b: Self, c: Self) -> Self;
    /// self < b as a mask (all bits, or none); false for a NaN on every target, unlike `>`
    fn lt(self, b: Self) -> Self;
    /// `a` where the mask is set, else `b`
    fn select(mask: Self, a: Self, b: Self) -> Self;
    /// self < b ? self : b, so `b` if either is a NaN
    fn min(self, b: Self) -> Self;
    /// self > b ? self : b
    fn max(self, b: Self) -> Self;
    fn abs(self) -> Self;
    fn and(self, b: Self) -> Self;
    fn or(self, b: Self) -> Self;
    fn xor(self, b: Self) -> Self;
    fn pow2i(self) -> Self;
    fn getexp(self) -> Self;
    fn getmant(self) -> Self;
}

impl Ops for f64 {
    fn lit(self, v: f64) -> f64 {
        v
    }
    fn add(self, b: f64) -> f64 {
        self + b
    }
    fn sub(self, b: f64) -> f64 {
        self - b
    }
    fn mul(self, b: f64) -> f64 {
        self * b
    }
    fn div(self, b: f64) -> f64 {
        self / b
    }
    fn fma(self, b: f64, c: f64) -> f64 {
        utils::fma(self, b, c)
    }
    fn fnma(self, b: f64, c: f64) -> f64 {
        utils::fma(-self, b, c)
    }
    fn lt(self, b: f64) -> f64 {
        utils::bool_to_f64(self < b)
    }
    fn select(mask: f64, a: f64, b: f64) -> f64 {
        if mask.to_bits() != 0 {
            a
        } else {
            b
        }
    }
    fn min(self, b: f64) -> f64 {
        if self < b {
            self
        } else {
            b
        }
    }
    fn max(self, b: f64) -> f64 {
        if self > b {
            self
        } else {
            b
        }
    }
    fn abs(self) -> f64 {
        f64::abs(self)
    }
    fn and(self, b: f64) -> f64 {
        f64::from_bits(self.to_bits() & b.to_bits())
    }
    fn or(self, b: f64) -> f64 {
        f64::from_bits(self.to_bits() | b.to_bits())
    }
    fn xor(self, b: f64) -> f64 {
        f64::from_bits(self.to_bits() ^ b.to_bits())
    }
    fn pow2i(self) -> f64 {
        utils::pow2i(self)
    }
    fn getexp(self) -> f64 {
        utils::getexp(self)
    }
    fn getmant(self) -> f64 {
        utils::getmant(self)
    }
}

/// 1.5 * 2^52: x + ROUND - ROUND is x (|x| < 2^51) rounded to an integer, ties to even
const ROUND: f64 = 6755399441055744.0;

/// a b + ROUND - ROUND: a b rounded to an integer
fn mul_round<T: Ops>(a: T, b: f64) -> T {
    a.fma(a.lit(b), a.lit(ROUND)).sub(a.lit(ROUND))
}

/// The polynomial with the coefficients `c`, the highest first, by Horner's rule
fn horner<T: Ops>(z: T, c: &[f64]) -> T {
    let mut p = z.lit(c[0]);
    for c in &c[1..] {
        p = p.fma(z, z.lit(*c));
    }
    p
}

/// 1/n! (n! is exact up to 22)
fn inv_fact(n: u32) -> f64 {
    1.0 / (1..=n).map(|i| i as f64).product::<f64>()
}

/******************************** exp *********************************/

// ln(2) in two parts (fdlibm): k * LN2_HI is exact for |k| < 2^20
const LN2_HI: f64 = f64::from_bits(0x3fe6_2e42_fee0_0000);
const LN2_LO: f64 = f64::from_bits(0x3dea_39ef_3579_3c76);

/// e^x 2^s for s = -1, 0 or 1.
///
/// x = k ln(2) + r with |r| <= ln(2) / 2; e^r is the Taylor polynomial of degree 13 (truncation
/// error below 4e-18), and the result e^r 2^k1 2^(k2 + s) with k1 + k2 = k, so that both powers are
/// normal numbers and the first product is exact. x is clamped to [-746, 711], beyond which the
/// result is 0 or inf (for every s); a NaN passes through the clamps.
fn exp_scaled<T: Ops>(x: T, s: f64) -> T {
    let x = x.lit(711.0).min(x);
    let x = x.lit(-746.0).max(x);
    let k = mul_round(x, LOG2_E);
    let r = k.fnma(x.lit(LN2_HI), x);
    let r = k.fnma(x.lit(LN2_LO), r);
    let c: Vec<f64> = (0..=13).rev().map(inv_fact).collect();
    let p = horner(r, &c);
    let k1 = mul_round(k, 0.5);
    let k2 = k.sub(k1);
    let k2 = if s == 0.0 { k2 } else { k2.add(x.lit(s)) };
    p.mul(k1.pow2i()).mul(k2.pow2i())
}

pub fn exp<T: Ops>(x: T) -> T {
    exp_scaled(x, 0.0)
}

/************************ hyperbolic functions ************************/

// With a = |x|, and the sign put back at the end (so that -0 and -inf are right). Below 1, Taylor
// series: no cancellation near 0. From 1 on, exponentials. A function has one division, whose
// numerator and denominator are selected.

/// sinh(a) for a < 1: a + a^3 (1/3! + a^2/5! + ... + a^16/19!), error below 1e-17 relative
fn sinh_small<T: Ops>(a: T, z: T) -> T {
    let c: Vec<f64> = (1..=9).rev().map(|k| inv_fact(2 * k + 1)).collect();
    a.mul(z).fma(horner(z, &c), a)
}

/// cosh(a) for a < 1: 1 + a^2/2! + ... + a^20/20!
fn cosh_small<T: Ops>(z: T) -> T {
    let c: Vec<f64> = (0..=10).rev().map(|k| inv_fact(2 * k)).collect();
    horner(z, &c)
}

/// `y` >= 0 with the sign of x
fn signed<T: Ops>(y: T, x: T) -> T {
    y.or(x.and(x.lit(-0.0)))
}

/// sinh(a) = h - 1/(4h) with h = e^a / 2, which overflows where sinh does
pub fn sinh<T: Ops>(x: T) -> T {
    let a = x.abs();
    let h = exp_scaled(a, -1.0);
    let big = h.sub(x.lit(0.25).div(h));
    let small = sinh_small(a, a.mul(a));
    signed(T::select(a.lt(x.lit(1.0)), small, big), x)
}

/// h + 1/(4h)
pub fn cosh<T: Ops>(x: T) -> T {
    let h = exp_scaled(x.abs(), -1.0);
    h.add(x.lit(0.25).div(h))
}

/// Below 1, a - a D/C with C = cosh(a) and D = C - sinh(a)/a, the series of 1/(2k)! - 1/(2k+1)!:
/// the correction is less than a quarter of a, and so is its error. From 1 on,
/// 1 - 2e^2 / (1 + e^2) with e = e^-a.
pub fn tanh<T: Ops>(x: T) -> T {
    let l = |v| x.lit(v);
    let a = x.abs();
    let e = exp(a.xor(l(-0.0)));
    let e2 = e.mul(e);
    let z = a.mul(a);
    let c: Vec<f64> = (1..=10)
        .rev()
        .map(|k| inv_fact(2 * k + 1) * (2 * k) as f64) // 1/(2k)! - 1/(2k+1)!
        .collect();
    let d = a.mul(z).mul(horner(z, &c));
    let small = a.lt(l(1.0));
    let num = T::select(small, d, e2.add(e2));
    let den = T::select(small, cosh_small(z), l(1.0).add(e2));
    let base = T::select(small, a, l(1.0));
    signed(base.sub(num.div(den)), x)
}

/// cosh(a) / sinh(a) below 1, else 1 + 2e^2 / (1 - e^2) with e = e^-a
pub fn coth<T: Ops>(x: T) -> T {
    let l = |v| x.lit(v);
    let a = x.abs();
    let e = exp(a.xor(l(-0.0)));
    let z = a.mul(a);
    let small = a.lt(l(1.0));
    let num = T::select(small, cosh_small(z), e.mul(e).mul(l(2.0)));
    let den = T::select(small, sinh_small(a, z), e.fnma(e, l(1.0)));
    let base = T::select(small, l(0.0), l(1.0));
    signed(base.add(num.div(den)), x)
}

/// g / (1 + g^2/4) with g = 2e^-a, which keeps the subnormal results
pub fn sech<T: Ops>(x: T) -> T {
    let g = exp_scaled(x.abs().xor(x.lit(-0.0)), 1.0);
    g.div(g.mul(g).fma(x.lit(0.25), x.lit(1.0)))
}

/// 1 / sinh(a) below 1, else g / (1 - g^2/4) with g = 2e^-a
pub fn csch<T: Ops>(x: T) -> T {
    let l = |v| x.lit(v);
    let a = x.abs();
    let g = exp_scaled(a.xor(l(-0.0)), 1.0);
    let small = a.lt(l(1.0));
    let num = T::select(small, l(1.0), g);
    let big = g.mul(g).fnma(l(0.25), l(1.0));
    let den = T::select(small, sinh_small(a, a.mul(a)), big);
    signed(num.div(den), x)
}

/************************* complex functions **************************/

// Of x + iy, from the real functions of x and y: a complex function is one fragment, the real ones
// written into it, sin y and cos y from one reduction and sinh x and cosh x from one exponential.
// They hold for |x| and |y| below the limits (`tests::COMPLEX`), and each part has a small error of its
// own, also where the other one is much larger.

/// (sin(x), cos(x))
fn sin_cos<T: Ops>(x: T) -> (T, T) {
    let (n, r, y) = reduce_pio2(x);
    let (s, c) = (sin_kernel(r, y), cos_kernel(r, y));
    let sin = T::select(x.abs().lt(x.lit(SIN_SMALL)), x, by_quadrant(n, s, c));
    (sin, by_quadrant(n.add(x.lit(1.0)), s, c))
}

/// (sinh(x), cosh(x), e^-|x| / 2)
fn sinh_cosh<T: Ops>(x: T) -> (T, T, T) {
    let a = x.abs();
    let h = exp_scaled(a, -1.0);
    let q = x.lit(0.25).div(h);
    let s = T::select(a.lt(x.lit(1.0)), sinh_small(a, a.mul(a)), h.sub(q));
    (signed(s, x), h.add(q), q)
}

fn neg<T: Ops>(x: T) -> T {
    x.xor(x.lit(-0.0))
}

pub fn cplx_exp<T: Ops>(x: T, y: T) -> (T, T) {
    let e = exp(x);
    let (s, c) = sin_cos(y);
    (e.mul(c), e.mul(s))
}

pub fn cplx_sin<T: Ops>(x: T, y: T) -> (T, T) {
    let (s, c) = sin_cos(x);
    let (sh, ch, _) = sinh_cosh(y);
    (s.mul(ch), c.mul(sh))
}

pub fn cplx_cos<T: Ops>(x: T, y: T) -> (T, T) {
    let (s, c) = sin_cos(x);
    let (sh, ch, _) = sinh_cosh(y);
    (c.mul(ch), neg(s.mul(sh)))
}

pub fn cplx_sinh<T: Ops>(x: T, y: T) -> (T, T) {
    let (s, c) = sin_cos(y);
    let (sh, ch, _) = sinh_cosh(x);
    (sh.mul(c), ch.mul(s))
}

pub fn cplx_cosh<T: Ops>(x: T, y: T) -> (T, T) {
    let (s, c) = sin_cos(y);
    let (sh, ch, _) = sinh_cosh(x);
    (ch.mul(c), sh.mul(s))
}

/// |x| from which on sinh(x)^2 + 1 is sinh(x)^2 and |sinh(x)| is cosh(x)
const LARGE: f64 = 22.0;

/// (sinh x cosh x + i sin y cos y) / (sinh^2 x + cos^2 y); a sum of squares, so no cancellation at the
/// poles. For large x, +-1 + i sin y cos y / cosh^2 x, whose square would overflow: 1 / cosh x is
/// 4 (e^-x / 2) there.
pub fn cplx_tanh<T: Ops>(x: T, y: T) -> (T, T) {
    let l = |v| x.lit(v);
    let (s, c) = sin_cos(y);
    let (sh, ch, q) = sinh_cosh(x);
    let large = l(LARGE).lt(x.abs());
    let d = T::select(large, ch, sh.fma(sh, c.mul(c)));
    let im = s.mul(c).div(d).mul(T::select(large, q.mul(l(4.0)), l(1.0)));
    let re = T::select(large, signed(l(1.0), x), sh.mul(ch).div(d));
    (re, im)
}

/// For coth and csch, whose denominator sinh^2 x + sin^2 y underflows for small arguments:
/// (sinh x, sin y) times the third value, a power of two, usually 1
fn scaled<T: Ops>(sh: T, s: T) -> (T, T, T) {
    const TINY: f64 = f64::from_bits((1023 - 500) << 52); // 2^-500
    const UP: f64 = f64::from_bits((1023 + 600) << 52);
    let small = sh.abs().max(s.abs()).lt(s.lit(TINY));
    let k = T::select(small, s.lit(UP), s.lit(1.0));
    (sh.mul(k), s.mul(k), k)
}

/// (sinh x cosh x - i sin y cos y) / (sinh^2 x + sin^2 y), for large x as tanh
pub fn cplx_coth<T: Ops>(x: T, y: T) -> (T, T) {
    let (re, im) = coth_parts(x, y);
    (re, neg(im))
}

/// The parts, the imaginary one negated; also for cot (and so on)
fn coth_parts<T: Ops>(x: T, y: T) -> (T, T) {
    let l = |v| x.lit(v);
    let (s, c) = sin_cos(y);
    let (sh, ch, q) = sinh_cosh(x);
    let (sh, s, k) = scaled(sh, s);
    let large = l(LARGE).lt(x.abs());
    let d = T::select(large, ch, sh.fma(sh, s.mul(s)));
    let k = T::select(large, q.mul(l(4.0)), k);
    let im = s.mul(c).div(d).mul(k);
    let re = T::select(large, signed(l(1.0), x), sh.mul(ch).div(d).mul(k));
    (re, im)
}

/// (cosh x cos y - i sinh x sin y) / (sinh^2 x + cos^2 y); for large x, (cos y -+ i sin y) / cosh x
pub fn cplx_sech<T: Ops>(x: T, y: T) -> (T, T) {
    let (re, im) = sech_parts(x, y);
    (re, neg(im))
}

fn sech_parts<T: Ops>(x: T, y: T) -> (T, T) {
    let l = |v| x.lit(v);
    let (s, c) = sin_cos(y);
    let (sh, ch, _) = sinh_cosh(x);
    let large = l(LARGE).lt(x.abs());
    let d = T::select(large, ch, sh.fma(sh, c.mul(c)));
    let a = T::select(large, l(1.0), ch);
    let b = T::select(large, signed(l(1.0), x), sh);
    (a.mul(c).div(d), b.mul(s).div(d))
}

/// (sinh x cos y - i cosh x sin y) / (sinh^2 x + sin^2 y); for large x, (+-cos y - i sin y) / cosh x
pub fn cplx_csch<T: Ops>(x: T, y: T) -> (T, T) {
    let (re, im) = csch_parts(x, y);
    (re, neg(im))
}

fn csch_parts<T: Ops>(x: T, y: T) -> (T, T) {
    let l = |v| x.lit(v);
    let (s, c) = sin_cos(y);
    let (sh, ch, _) = sinh_cosh(x);
    let (sh, s, k) = scaled(sh, s);
    let large = l(LARGE).lt(x.abs());
    let d = T::select(large, ch, sh.fma(sh, s.mul(s)));
    let a = T::select(large, l(1.0), ch);
    let b = T::select(large, signed(l(1.0), x), sh);
    (b.mul(c).div(d).mul(k), a.mul(s).div(d).mul(k))
}

/***************************** logarithms *****************************/

// fdlibm's: x = 2^k (1 + f) with 1 + f in [sqrt(2)/2, sqrt(2)] (subnormals times 2^54 first), and
// log(1 + f) = f - f^2/2 + s (f^2/2 + R(s^2)) with s = f / (2 + f) and the minimax polynomial R

/// (k, f), for a positive finite x
fn log_reduce<T: Ops>(x: T) -> (T, T) {
    let sub = x.lt(x.lit(f64::MIN_POSITIVE));
    let xs = T::select(sub, x.mul(x.lit(18014398509481984.0)), x);
    let k = xs.getexp().sub(sub.and(x.lit(54.0)));
    let m = xs.getmant();
    let big = x.lit(SQRT_2).lt(m);
    let m = T::select(big, m.mul(x.lit(0.5)), m);
    (k.add(big.and(x.lit(1.0))), m.sub(x.lit(1.0)))
}

/// R(s^2): log((1 + s) / (1 - s)) = 2s + s R for |s| <= 0.1716
#[allow(clippy::excessive_precision)] // fdlibm's coefficients, as published
fn log_poly<T: Ops>(s: T) -> T {
    let z = s.mul(s);
    let w = z.mul(z);
    let even = [
        1.531383769920937332e-01,
        2.222219843214978396e-01,
        3.999999999940941908e-01,
    ];
    let odd = [
        1.479819860511658591e-01,
        1.818357216161805012e-01,
        2.857142874366239149e-01,
        6.666666666666735130e-01,
    ];
    z.fma(horner(w, &odd), w.mul(horner(w, &even)))
}

/// (f^2/2, s (f^2/2 + R))
fn log_kernel<T: Ops>(f: T) -> (T, T) {
    let hfsq = f.mul(f).mul(f.lit(0.5));
    let s = f.div(f.add(f.lit(2.0)));
    let r = log_poly(s);
    (hfsq, s.mul(hfsq.add(r)))
}

/// The logarithm `r` of x, with those of the special values: -inf for zeros, NaN for negative
/// numbers and NaN, inf for inf
fn log_special<T: Ops>(x: T, r: T) -> T {
    let r = r.add(x.sub(x)); // a NaN for a NaN (and inf, which the select replaces)
    let r = T::select(x.lit(f64::MAX).lt(x), x, r);
    let nonpositive = T::select(x.lt(x.lit(0.0)), x.lit(f64::NAN), x.lit(f64::NEG_INFINITY));
    T::select(x.lt(x.lit(f64::from_bits(1))), nonpositive, r)
}

pub fn ln<T: Ops>(x: T) -> T {
    let (k, f) = log_reduce(x);
    let (hfsq, t) = log_kernel(f);
    let r = hfsq.sub(k.fma(x.lit(LN2_LO), t));
    log_special(x, k.fma(x.lit(LN2_HI), f.sub(r)))
}

/// log(1 + f) in two parts, hi + lo, times 1/ln(10) in two parts, plus k log10(2) in two parts
#[allow(clippy::excessive_precision)]
pub fn log10<T: Ops>(x: T) -> T {
    const LOG10_E_LO: f64 = 1.0983196502167651e-17;
    // the high part has trailing zeros: k times it is exact (fdlibm)
    const LOG10_2_HI: f64 = 3.01029995663611771306e-01;
    const LOG10_2_LO: f64 = 3.69423907715893078616e-13;
    let (k, f) = log_reduce(x);
    let (hfsq, t) = log_kernel(f);
    let hi = f.sub(hfsq);
    let lo = f.sub(hi).sub(hfsq).add(t);
    let p = hi.mul(x.lit(LOG10_E));
    // the error of p, and the low parts
    let e = hi.fma(x.lit(LOG10_E), p.xor(x.lit(-0.0)));
    let e = hi.fma(x.lit(LOG10_E_LO), e);
    let e = lo.fma(x.lit(LOG10_E), e);
    let e = k.fma(x.lit(LOG10_2_LO), e);
    let y = k.mul(x.lit(LOG10_2_HI));
    let w = y.add(p);
    log_special(x, w.add(e.add(y.sub(w).add(p))))
}

/// ln |x + iy| = ln(x^2 + y^2) / 2: with the larger part a = 2^k m, 1 <= m < 2, the sum of squares divided
/// by 2^2k, minus 1 (or 2^j), in two parts, with every rounding error, so that it is right also where
/// |x + iy| is next to 1 and its logarithm next to 0; then as `ln`. For parts below 2^1023 that are not
/// subnormal, if not both; `k0` is added to k.
fn ln_abs<T: Ops>(x: T, y: T, k0: T) -> T {
    let l = |v| x.lit(v);
    let (ax, ay) = (x.abs(), y.abs());
    let (a, b) = (ax.max(ay), ax.min(ay));
    let k = a.getexp();
    let s = neg(k).pow2i();
    let (a1, b1) = (a.mul(s), b.mul(s));
    let (h, g) = (a1.mul(a1), b1.mul(b1));
    let (he, ge) = (a1.fma(a1, neg(h)), b1.fma(b1, neg(g)));
    let m = h.add(g); // in [1, 8)
    let me = h.sub(m).add(g);
    let p = he.add(ge);
    let pe = he.sub(p).add(ge);
    let j = m.getexp().add(l(SQRT_2).lt(m.getmant()).and(l(1.0)));
    let q = neg(j).pow2i();
    // f + me + p + pe = f1 + e, the first three divided by 2^j too
    let f = m.mul(q).sub(l(1.0)); // exact
    let (me, p) = (me.mul(q), p.mul(q));
    let u = f.add(me);
    let f1 = u.add(p);
    let e = u.sub(f1).add(p).add(f.sub(u).add(me));
    let e = pe.fma(q, e);
    let k = k.add(k0).fma(l(2.0), j);
    let (hfsq, t) = log_kernel(f1);
    let r = hfsq.sub(k.fma(l(LN2_LO), t.add(e)));
    let r = k.fma(l(LN2_HI), f1.sub(r)).mul(l(0.5));
    T::select(a.lt(l(f64::from_bits(1))), l(f64::NEG_INFINITY), r)
}

/// atan(t) = t - t z P(z) with z = t^2, for |t| <= 0.4143: fdlibm's polynomial
#[allow(clippy::excessive_precision)]
fn atan_poly<T: Ops>(z: T) -> T {
    horner(
        z,
        &[
            1.62858201153657823623e-02,
            -3.65315727442169155270e-02,
            4.97687799461593236017e-02,
            -5.83357013379057348645e-02,
            6.66107313738753120669e-02,
            -7.69187620504482999495e-02,
            9.09088713343650656196e-02,
            -1.11111104054623557880e-01,
            1.42857142725034663711e-01,
            -1.99999999998764832476e-01,
            3.33333333333329318027e-01,
        ],
    )
}

/// atan2(y, x), with the signs of zeros, for parts below 2^1023: n pi/4 +- atan(t) with t in
/// [-0.4143, 0.4143]
fn atan2<T: Ops>(y: T, x: T) -> T {
    let l = |v| x.lit(v);
    let (ax, ay) = (x.abs(), y.abs());
    let (a, b) = (ax.min(ay), ax.max(ay));
    let mid = b.mul(l(SQRT_2 - 1.0)).lt(a);
    let den = T::select(mid, a.add(b), b).max(l(f64::from_bits(1))); // (0 / 0 is 0 here)
    let t = T::select(mid, a.sub(b), a).div(den);
    let z = t.mul(t);
    let p = atan_poly(z);
    let r = z.mul(p).fnma(t, t);
    // the other octants: pi/2 - r for ay > ax, then pi - r for a negative x (or -0)
    let (swap, left) = (ax.lt(ay), signed(l(1.0), x).lt(l(0.0)));
    let n = mid.and(l(1.0));
    let n = T::select(swap, l(2.0).sub(n), n);
    let n = T::select(left, l(4.0).sub(n), n);
    let r = r.xor(swap.xor(left).and(l(-0.0)));
    let r = n.fma(l(PIO2[1] / 2.0), r);
    signed(n.fma(l(PIO2[0] / 2.0), r), y)
}

pub fn cplx_ln<T: Ops>(x: T, y: T) -> (T, T) {
    let l = |v| x.lit(v);
    // subnormal numbers times 2^54
    let sub = x.abs().max(y.abs()).lt(l(f64::MIN_POSITIVE));
    let up = T::select(sub, l(18014398509481984.0), l(1.0));
    let (x, y) = (x.mul(up), y.mul(up));
    let im = atan2(y, x); // first: so fewer registers are in use at once
    (ln_abs(x, y, sub.and(l(-54.0))), im)
}

pub fn cplx_log10<T: Ops>(x: T, y: T) -> (T, T) {
    let (re, im) = cplx_ln(x, y);
    (re.mul(x.lit(LOG10_E)), im.mul(x.lit(LOG10_E)))
}

/***************** complex functions of real arguments *****************/

// f(x + iy) for y = 0 or -0: the real function, and a zero with the sign that the complex function gives it
// (that of y f'(x)). At less than half the cost, and with the smaller errors of the real function.
//
// NOTE: y must be 0 or -0; nothing here checks it (the kernels do, before the call: `libm::inline`). For
// any other y the real part is still that of f(x), but the imaginary part is meaningless: most of
// these functions return y itself or -y (sin_re(x + iy) = sin(x) +- iy), and the logarithms of a
// negative x mix the bits of y and pi. It is not set to 0, because the sign of the zero must be kept: it
// selects the side of a branch cut in what follows, e.g. ln(-2 + 0i) and ln(-2 - 0i) are ln(2) +- i pi.

/// `y` with its sign changed if `s` is negative
fn flip<T: Ops>(y: T, s: T) -> T {
    y.xor(s.and(s.lit(-0.0)))
}

pub fn cplx_exp_re<T: Ops>(x: T, y: T) -> (T, T) {
    (exp(x), y)
}

pub fn cplx_sin_re<T: Ops>(x: T, y: T) -> (T, T) {
    let (s, c) = sin_cos(x);
    (s, flip(y, c))
}

pub fn cplx_cos_re<T: Ops>(x: T, y: T) -> (T, T) {
    let (s, c) = sin_cos(x);
    (c, neg(flip(y, s)))
}

pub fn cplx_sinh_re<T: Ops>(x: T, y: T) -> (T, T) {
    (sinh(x), y)
}

pub fn cplx_cosh_re<T: Ops>(x: T, y: T) -> (T, T) {
    (cosh(x), flip(y, x))
}

pub fn cplx_tanh_re<T: Ops>(x: T, y: T) -> (T, T) {
    (tanh(x), y)
}

pub fn cplx_coth_re<T: Ops>(x: T, y: T) -> (T, T) {
    (coth(x), neg(y))
}

pub fn cplx_sech_re<T: Ops>(x: T, y: T) -> (T, T) {
    (sech(x), neg(flip(y, x)))
}

pub fn cplx_csch_re<T: Ops>(x: T, y: T) -> (T, T) {
    (csch(x), neg(y))
}

const PI_LN10: f64 = 1.3643763538418414;

/// `y` for a positive x, +-pi for a negative one (or -0)
fn arg_re<T: Ops>(x: T, y: T, pi: f64) -> T {
    let left = signed(x.lit(1.0), x).lt(x.lit(0.0));
    y.or(left.and(x.lit(pi)))
}

pub fn cplx_ln_re<T: Ops>(x: T, y: T) -> (T, T) {
    (ln(x.abs()), arg_re(x, y, std::f64::consts::PI))
}

pub fn cplx_log10_re<T: Ops>(x: T, y: T) -> (T, T) {
    (log10(x.abs()), arg_re(x, y, PI_LN10))
}

/**************************** sin and cos *****************************/

/// Below it (in absolute value) sin and cos are accurate; the kernels call the C functions from
/// it on, and for infinities and NaN. 2^30.
pub const TRIG_LIMIT: f64 = 1073741824.0;

/// 2^-26: below it sin(x) is x (which keeps the sign of a zero)
const SIN_SMALL: f64 = 1.4901161193847656e-8;

/// pi/2 = PIO2[0] + PIO2[1] + PIO2[2] to 160 bits
const PIO2: [f64; 3] = [
    std::f64::consts::FRAC_PI_2,
    6.123233995736766e-17,
    -1.4973849048591698e-33,
];

/// x = n pi/2 + r + y with an integer n and |r| <= pi/4 or so. With a fused multiply-add, x - n PIO2[0]
/// is exact: x and n PIO2[0] are multiples of 2^-53 and their difference is below 1.
fn reduce_pio2<T: Ops>(x: T) -> (T, T, T) {
    let n = mul_round(x, std::f64::consts::FRAC_2_PI);
    let r0 = n.fnma(x.lit(PIO2[0]), x);
    let w = n.mul(x.lit(PIO2[1]));
    let r = r0.sub(w);
    // y: the rounding errors of r and w, and pi/2's third part. r0 - r is exact, also next to a multiple
    // of pi/2, where r0 and w cancel (r = r0 - n PIO2[1] in one step would lose the error there)
    let y = r0.sub(r).sub(w).add(n.fnma(x.lit(PIO2[1]), w));
    (n, r, n.fnma(x.lit(PIO2[2]), y))
}

/// sin(r + y) = r - the result, fdlibm's minimax polynomial
fn sin_terms<T: Ops>(r: T, y: T) -> T {
    let z = r.mul(r);
    let p = horner(
        z,
        &[
            1.58969099521155010221e-10,
            -2.50507602534068634195e-08,
            2.75573137070700676789e-06,
            -1.98412698298579493134e-04,
            8.33333333332248946124e-03,
        ],
    );
    let v = z.mul(r);
    // r - ((z (y/2 - v p) - y) - v S1)
    let a = v.fnma(p, y.mul(r.lit(0.5)));
    let a = z.fma(a, y.xor(r.lit(-0.0)));
    v.fnma(r.lit(-1.66666666666666324348e-01), a)
}

fn sin_kernel<T: Ops>(r: T, y: T) -> T {
    r.sub(sin_terms(r, y))
}

/// cos(r + y), fdlibm's, as a sum: 1 - r^2/2 rounded, and the rest
fn cos_terms<T: Ops>(r: T, y: T) -> (T, T) {
    let z = r.mul(r);
    let p = horner(
        z,
        &[
            -1.13596475577881948265e-11,
            2.08757232129817482790e-09,
            -2.75573143513906633035e-07,
            2.48015872894767294178e-05,
            -1.38888888888741095749e-03,
            4.16666666666666019037e-02,
        ],
    );
    let hz = z.mul(r.lit(0.5));
    let w = r.lit(1.0).sub(hz);
    let e = r.lit(1.0).sub(w).sub(hz); // the rounding error of w
    (w, z.mul(z).fma(p, r.fnma(y, e)))
}

fn cos_kernel<T: Ops>(r: T, y: T) -> T {
    let (w, e) = cos_terms(r, y);
    w.add(e)
}

/// (whether n is odd, a value with the sign - for n mod 4 = 2, 3), for |n| < 2^41. The bits of n:
/// pow2i(1024 n - 1023) has bit 1 of n as its sign, and bit 0 as the top bit of its exponent, which 2.0 is
/// alone.
fn quadrant<T: Ops>(n: T) -> (T, T) {
    let t = n.fma(n.lit(1024.0), n.lit(-1023.0)).pow2i();
    (n.lit(0.0).lt(t.and(n.lit(2.0))), t)
}

/// s, c, -s, -c for n mod 4 = 0, 1, 2, 3
fn by_quadrant<T: Ops>(n: T, s: T, c: T) -> T {
    let (odd, t) = quadrant(n);
    T::select(odd, c, s).xor(t.and(n.lit(-0.0)))
}

pub fn sin<T: Ops>(x: T) -> T {
    let (n, r, y) = reduce_pio2(x);
    let v = by_quadrant(n, sin_kernel(r, y), cos_kernel(r, y));
    T::select(x.abs().lt(x.lit(SIN_SMALL)), x, v)
}

/// sin(x + pi/2)
pub fn cos<T: Ops>(x: T) -> T {
    let (n, r, y) = reduce_pio2(x);
    by_quadrant(n.add(x.lit(1.0)), sin_kernel(r, y), cos_kernel(r, y))
}

/********************** tan, cot, sec and csc *************************/

// Quotients of sin and cos of the reduced argument, each in two parts, with the quotient's rounding error
// put right: one division, and an error little above half an ulp. They hold below TRIG_LIMIT too.

/// 2^-27: below it tan(x) is x, and cot(x) and csc(x) are 1/x
const TAN_SMALL: f64 = 7.450580596923828e-9;

/// (a.0 + a.1) / (b.0 + b.1) in two parts, and 1 / b.0
fn quotient<T: Ops>(a: (T, T), b: (T, T)) -> (T, T, T) {
    let inv = b.0.lit(1.0).div(b.0);
    let q = a.0.mul(inv);
    let rest = q.fnma(b.0, a.0).add(q.fnma(b.1, a.1));
    (q, rest.mul(inv), inv)
}

/// (1 / (b.0 + b.1), 1 / b.0)
fn reciprocal<T: Ops>(b: (T, T)) -> (T, T) {
    let one = b.0.lit(1.0);
    let inv = one.div(b.0);
    let rest = inv.fnma(b.1, inv.fnma(b.0, one));
    (rest.fma(inv, inv), inv)
}

/// n and, of the reduced argument, sin and cos in two parts
fn sin_cos_parts<T: Ops>(x: T) -> (T, (T, T), (T, T)) {
    let (n, r, y) = reduce_pio2(x);
    let t = sin_terms(r, y);
    let s = r.sub(t);
    let (w, u) = cos_terms(r, y);
    let c = w.add(u);
    (n, (s, r.sub(s).sub(t)), (c, w.sub(c).add(u)))
}

fn select2<T: Ops>(mask: T, a: (T, T), b: (T, T)) -> (T, T) {
    (T::select(mask, a.0, b.0), T::select(mask, a.1, b.1))
}

pub fn tan<T: Ops>(x: T) -> T {
    let (n, s, c) = sin_cos_parts(x);
    let (odd, _) = quadrant(n);
    // s / c, or -c / s
    let (q, e, _) = quotient(select2(odd, c, s), select2(odd, s, c));
    let v = q.add(e).xor(odd.and(x.lit(-0.0)));
    T::select(x.abs().lt(x.lit(TAN_SMALL)), x, v)
}

pub fn cot<T: Ops>(x: T) -> T {
    let (n, s, c) = sin_cos_parts(x);
    let (odd, _) = quadrant(n);
    let small = x.abs().lt(x.lit(TAN_SMALL));
    // c / s, or -s / c
    let den = select2(odd, c, s);
    let den = (T::select(small, x, den.0), den.1);
    let (q, e, inv) = quotient(select2(odd, s, c), den);
    T::select(small, inv, q.add(e).xor(odd.and(x.lit(-0.0))))
}

/// sec(x), with n and sin and cos of the reduced argument
fn sec_parts<T: Ops>(x: T) -> (T, T, T, T) {
    let (n, s, c) = sin_cos_parts(x);
    let (odd, t) = quadrant(n.add(x.lit(1.0)));
    let (v, _) = reciprocal(select2(odd, c, s));
    (v.xor(t.and(x.lit(-0.0))), n, s.0, c.0)
}

pub fn sec<T: Ops>(x: T) -> T {
    sec_parts(x).0
}

/// The same for csc(x)
fn csc_parts<T: Ops>(x: T) -> (T, T, T, T) {
    let (n, s, c) = sin_cos_parts(x);
    let (odd, t) = quadrant(n);
    let small = x.abs().lt(x.lit(TAN_SMALL));
    let den = select2(odd, c, s);
    let (v, inv) = reciprocal((T::select(small, x, den.0), den.1));
    let v = T::select(small, inv, v.xor(t.and(x.lit(-0.0))));
    (v, n, s.0, c.0)
}

pub fn csc<T: Ops>(x: T) -> T {
    csc_parts(x).0
}

// tan(z) = -i tanh(iz), cot(z) = i coth(iz), sec(z) = sech(iz), csc(z) = i csch(iz)

pub fn cplx_tan<T: Ops>(x: T, y: T) -> (T, T) {
    let (re, im) = cplx_tanh(y, x);
    (im, re)
}

pub fn cplx_cot<T: Ops>(x: T, y: T) -> (T, T) {
    let (re, im) = coth_parts(y, x);
    (im, neg(re))
}

pub fn cplx_sec<T: Ops>(x: T, y: T) -> (T, T) {
    sech_parts(y, x)
}

pub fn cplx_csc<T: Ops>(x: T, y: T) -> (T, T) {
    let (re, im) = csch_parts(y, x);
    (im, neg(re))
}

pub fn cplx_tan_re<T: Ops>(x: T, y: T) -> (T, T) {
    (tan(x), y)
}

pub fn cplx_cot_re<T: Ops>(x: T, y: T) -> (T, T) {
    (cot(x), neg(y))
}

pub fn cplx_sec_re<T: Ops>(x: T, y: T) -> (T, T) {
    let (v, n, s, c) = sec_parts(x);
    (v, flip(y, by_quadrant(n, s, c)))
}

pub fn cplx_csc_re<T: Ops>(x: T, y: T) -> (T, T) {
    let (v, n, s, c) = csc_parts(x);
    (v, neg(flip(y, by_quadrant(n.add(x.lit(1.0)), s, c))))
}

/************************* arctan and arctanh *************************/

/// With a = |x|: atan(a), pi/4 + atan((a - 1) / (a + 1)) from tan(pi/8) on, pi/2 + atan(-1/a) from
/// tan(3 pi/8) on; the quotient and the sum with their rounding errors
pub fn arctan<T: Ops>(x: T) -> T {
    let l = |v| x.lit(v);
    let a = l(1152921504606846976.0).min(x.abs()); // 2^60, where it is pi/2; a NaN stays
    let mid = l(SQRT_2 - 1.0).lt(a);
    let big = l(SQRT_2 + 1.0).lt(a);
    let (u, v) = (a.sub(l(1.0)), a.add(l(1.0)));
    let between = mid.and(a.lt(l(SQRT_2 + 1.0)));
    let ue = a.sub(u.add(l(1.0))).and(between);
    let ve = a.sub(v.sub(l(1.0))).and(between);
    let num = T::select(big, l(-1.0), T::select(mid, u, a));
    let den = T::select(big, a, T::select(mid, v, l(1.0)));
    let (t, e, _) = quotient((num, ue), (den, ve));
    let z = t.mul(t);
    let n = T::select(big, l(2.0), mid.and(l(1.0)));
    let hi = n.mul(l(PIO2[0] / 2.0)); // exact
    let h = hi.add(t);
    let lo = t.mul(z).fnma(atan_poly(z), n.fma(l(PIO2[1] / 2.0), e));
    signed(h.add(hi.sub(h).add(t).add(lo)), x)
}

/// ln|(1 + a) / (1 - a)| / 2 for a >= 0, not 1: with u = 1 + a, v = |1 - a| and u / v = 2^k m, m in
/// [sqrt(2)/2, sqrt(2)], it is k ln(2) / 2 + atanh(s), s = (u - 2^k v) / (u + 2^k v), the logarithm's
/// polynomial. For k = 0, s is a (or 1/a for a > 1): no cancellation near 0.
fn atanh_abs<T: Ops>(a: T) -> T {
    let l = |v| a.lit(v);
    let one = l(1.0);
    let (u, p) = (a.add(one), one.sub(a));
    let ue = a.sub(u.sub(one)); // the rounding errors (where k is not 0: a < 6)
    let pe = one.sub(p).sub(a);
    let v = p.abs();
    let (mu, mv) = (u.getmant(), v.getmant());
    let up = mv.mul(l(SQRT_2)).lt(mu).and(one);
    let down = mu.mul(l(SQRT_2)).lt(mv).and(one);
    let k = u.getexp().sub(v.getexp()).add(up).sub(down);
    let zero = k.abs().lt(l(0.5));
    let q = k.pow2i();
    let ve = pe.mul(q);
    let num = u.sub(v.mul(q)); // exact
    let u2 = u.add(u);
    let den = u2.sub(num); // u + 2^k v
    let den_e = u2.sub(den).sub(num).add(ue.add(ve));
    let num = select2(zero, (a.min(one), l(0.0)), (num, ue.sub(ve)));
    let den = select2(zero, (a.max(one), l(0.0)), (den, den_e));
    let (s, e, _) = quotient(num, den);
    half_log(k, s, e)
}

/// k ln(2) / 2 + atanh(s) + e
fn half_log<T: Ops>(k: T, s: T, e: T) -> T {
    let l = |v| k.lit(v);
    let hi = k.mul(l(LN2_HI * 0.5)); // exact
    let h = hi.add(s);
    let lo = s.mul(l(0.5)).fma(log_poly(s), k.fma(l(LN2_LO * 0.5), e));
    h.add(hi.sub(h).add(s).add(lo))
}

pub fn arctanh<T: Ops>(x: T) -> T {
    let l = |v| x.lit(v);
    let a = x.abs();
    let outside = T::select(a.lt(l(1.0 + f64::EPSILON)), l(f64::INFINITY), l(f64::NAN));
    signed(T::select(a.lt(l(1.0)), atanh_abs(a), outside), x)
}

// The absolute values of the parts of atanh(x + iy), for parts below 2^1023, with a = |x| and b = |y|. Two
// functions, one after the other, so that few registers are in use at once: `atanh_re` takes the absolute
// values with another operation, else the allocator would share these and all that depends on them, and
// hold them during `atanh_im`.

/// 2^-600 for large parts, whose squares would overflow, else 1
fn atanh_scale<T: Ops>(a: T, b: T) -> T {
    const BIG: f64 = f64::from_bits((1023 + 500) << 52); // 2^500
    const DOWN: f64 = f64::from_bits((1023 - 600) << 52);
    T::select(a.lit(BIG).lt(a.max(b)), a.lit(DOWN), a.lit(1.0))
}

/// atan2(2b, (1 - a)(1 + a) - b^2) / 2
fn atanh_im<T: Ops>(x: T, y: T) -> T {
    let one = x.lit(1.0);
    let (a, b) = (x.abs(), y.abs());
    let scale = atanh_scale(a, b);
    let bs = b.mul(scale);
    let pq = one.sub(a).mul(scale).mul(one.add(a).mul(scale));
    atan2(bs.add(bs).mul(scale), bs.fnma(bs, pq)).mul(x.lit(0.5))
}

/// ln(((1 + a)^2 + b^2) / ((1 - a)^2 + b^2)) / 4. The quotient is 2^k m as in `atanh_abs`; for k = 0,
/// s = 2a / (1 + a^2 + b^2).
fn atanh_re<T: Ops>(x: T, y: T) -> T {
    const TINY: f64 = f64::from_bits((1023 - 500) << 52); // 2^-500
    const UP: f64 = f64::from_bits((1023 + 600) << 52);
    let l = |v| x.lit(v);
    let one = l(1.0);
    let mask = l(f64::from_bits(!(1 << 63)));
    let (a, b) = (x.and(mask), y.and(mask));
    let scale = atanh_scale(a, b);
    let (qs, bs) = (one.add(a).mul(scale), b.mul(scale));
    let n = qs.fma(qs, bs.mul(bs));
    // next to 1 the squares of the denominator would underflow
    let p = one.sub(a);
    let near = p.abs().max(b).lt(l(TINY));
    let scale_d = T::select(near, l(UP), scale);
    let (pd, bd) = (p.mul(scale_d), b.mul(scale_d));
    let d = pd.fma(pd, bd.mul(bd));
    let k = n.getexp().sub(d.getexp()).add(near.and(l(1200.0)));
    let (mn, md) = (n.getmant(), d.getmant());
    let up = md.mul(l(SQRT_2)).lt(mn).and(one);
    let down = mn.mul(l(SQRT_2)).lt(md).and(one);
    let j = up.sub(down);
    let k = k.add(j);
    let zero = k.abs().lt(l(0.5));
    let v = md.mul(j.pow2i());
    let num = T::select(zero, a.mul(scale).mul(l(4.0)), mn.sub(v));
    let den = T::select(zero, n.add(d), mn.add(v));
    let s = num.div(den).mul(scale); // (scale is not 1 only for k = 0)
    let k = T::select(d.lt(l(f64::from_bits(1))), l(f64::INFINITY), k); // the pole
    let hi = k.mul(l(LN2_HI * 0.5));
    let r = s.mul(l(0.5)).fma(log_poly(s), k.mul(l(LN2_LO * 0.5)));
    hi.add(s.add(r)).mul(l(0.5))
}

// On the branch cuts both zeros are on the same side, as for the functions that the kernels call
// otherwise (num_complex's, by its formulas with logarithms): atanh(x +- 0i) has the imaginary part
// -pi/2 for x > 1 and pi/2 for x < -1, and atan(+-0 + iy) the real part pi/2 for y > 1, -pi/2 for y < -1.

pub fn cplx_arctanh<T: Ops>(x: T, y: T) -> (T, T) {
    let l = |v| x.lit(v);
    let cut = l(1.0).lt(x.abs()).and(neg(x));
    let side = T::select(l(0.0).lt(y.abs()), y, cut);
    let im = signed(atanh_im(x, y), side);
    (signed(atanh_re(x, y), x), im)
}

/// -i atanh(iz)
pub fn cplx_arctan<T: Ops>(x: T, y: T) -> (T, T) {
    let l = |v| x.lit(v);
    let on_axis = T::select(l(1.0).lt(y.abs()), y, x);
    let side = T::select(l(0.0).lt(x.abs()), x, on_axis);
    let re = signed(atanh_im(y, x), side);
    // (a real number's result has a zero with its own sign)
    let sign = T::select(l(0.0).lt(y.abs()), y, x);
    (re, signed(atanh_re(y, x), sign))
}

pub fn cplx_arctan_re<T: Ops>(x: T, y: T) -> (T, T) {
    (arctan(x), signed(y.abs(), x))
}

/// Also for |x| > 1, where the real function is NaN
pub fn cplx_arctanh_re<T: Ops>(x: T, _: T) -> (T, T) {
    let l = |v| x.lit(v);
    let a = x.abs();
    let pole = a.sub(l(1.0)).abs().lt(l(f64::from_bits(1)));
    let re = T::select(pole, l(f64::INFINITY), atanh_abs(a));
    let im = signed(l(PIO2[0]), neg(x));
    (signed(re, x), l(1.0).lt(a).and(im))
}

/******************************** erf *********************************/

// fdlibm's erf (s_erf.c, Sun Microsystems 1993: "Permission to use, copy, modify, and distribute this
// software is freely granted, provided that this notice is preserved"), its coefficients by bit pattern.
// With a = |x| and the sign put back at the end, four ranges, each with a rational approximation R/S:
//
//   a < 0.84375          erf = a + a R(z)/S(z), z = a^2
//   0.84375 <= a < 1.25  erf = erx + R(s)/S(s), s = a - 1
//   1.25 <= a < 1/0.35   erf = 1 - e^(-a^2 - 0.5625 + R(t)/S(t)) / a, t = 1/a^2
//   1/0.35 <= a          the same with other coefficients; from 6 on erfc(a) < ulp(1)/2 and the result is 1
//
// Straight-line: one R/S, its variable and each coefficient selected by range, and one exponential
// (fdlibm, without fused multiply-adds, splits it in two to keep a^2 exact: here a^2 = h + l, with
// l from a fused multiply-add).

/// erf(1) to 24 bits (fdlibm's erx)
const ERX: u64 = 0x3feb_0ac1_6000_0000;

/// The upper limits of the ranges below 6: 0.84375, 1.25 and fdlibm's 1/0.35 (to its 32 high bits)
const ERF_RANGES: [u64; 3] = [
    0x3feb_0000_0000_0000,
    0x3ff4_0000_0000_0000,
    0x4006_db6d_0000_0000,
];

/// The numerators of the four ranges, the highest coefficient first, padded with zeros to degree 7
const ERF_R: [[u64; 8]; 4] = [
    [
        0,
        0,
        0,
        0xbef8_ead6_1200_16ac, // pp4
        0xbf77_a291_2366_68e4,
        0xbf9d_2a51_dbd7_194f,
        0xbfd4_cd7d_691c_b913,
        0x3fc0_6eba_8214_db68, // pp0
    ],
    [
        0,
        0xbf61_bf38_0a96_073f, // pa6
        0x3fa2_2a36_5997_95eb,
        0xbfbc_6398_3d3e_28ec,
        0x3fd4_5fca_8051_20e4,
        0xbfd7_d240_fbb8_c3f1,
        0x3fda_8d00_ad92_b34d,
        0xbf63_59b8_bef7_7538, // pa0
    ],
    [
        0xc023_a0ef_c69a_c25c, // ra7
        0xc054_5265_57e4_d2f2,
        0xc067_135c_ebcc_abb2,
        0xc064_4cb1_8428_2266,
        0xc04f_300a_e4cb_a38d,
        0xc025_1e04_41b0_e726,
        0xbfe6_3416_e4ba_7360,
        0xbf84_3412_600d_6435, // ra0
    ],
    [
        0,
        0xc07e_384e_9bdc_383f, // rb6
        0xc090_0461_6a2e_5992,
        0xc083_ec88_1375_f228,
        0xc064_145d_43c5_ed98,
        0xc031_c209_555f_995a,
        0xbfe9_93ba_70c2_85de,
        0xbf84_3412_39e8_6f4a, // rb0
    ],
];

/// The denominators, the highest coefficient first, padded to degree 8; the constant term, 1, is left out
const ERF_S: [[u64; 8]; 4] = [
    [
        0,
        0,
        0,
        0xbed0_9c43_42a2_6120, // qq5
        0x3f21_5dc9_221c_1a10,
        0x3f74_d022_c4d3_6b0f,
        0x3fb0_a54c_5536_ceba,
        0x3fd9_7779_cdda_dc09, // qq1
    ],
    [
        0,
        0,
        0x3f88_8b54_5735_151d, // qa6
        0x3f8b_edc2_6b51_dd1c,
        0x3fc0_2660_e763_351f,
        0x3fb2_635c_d99f_e9a7,
        0x3fe1_4af0_92eb_6f33,
        0x3fbb_3e66_18ee_e323, // qa1
    ],
    [
        0xbfae_eff2_ee74_9a62, // sa8
        0x401a_47ef_8e48_4a93,
        0x405b_28a3_ee48_ae2c,
        0x407a_d021_5770_0314,
        0x4084_2b19_21ec_2868,
        0x407b_290d_d58a_1a71,
        0x4061_350c_526a_e721,
        0x4033_a6b9_bd70_7687, // sa1
    ],
    [
        0,
        0xc036_70e2_4271_2d62, // sb7
        0x407d_a874_e79f_e763,
        0x40a3_f219_cedf_3be6,
        0x40a8_ffb7_688c_246a,
        0x4098_02eb_189d_5118,
        0x4074_5cae_221b_9f0a,
        0x403e_568b_261d_5190, // sb1
    ],
];

/// The value of the range of each lane (`masks`: a < each limit, false for a NaN) among the four; a
/// constant if they are all the same
fn by_range<T: Ops>(masks: [T; 3], v: [f64; 4]) -> T {
    let l = |v| masks[0].lit(v);
    if v.iter().all(|c| c.to_bits() == v[0].to_bits()) {
        return l(v[0]);
    }
    let low = T::select(masks[2], l(v[2]), l(v[3]));
    let low = T::select(masks[1], l(v[1]), low);
    T::select(masks[0], l(v[0]), low)
}

/// The polynomial of `coefs` (each a coefficient of the four ranges, the highest first) at t, by
/// Horner's rule; `one`: plus a constant term 1
fn erf_poly<T: Ops>(masks: [T; 3], t: T, coefs: [[u64; 8]; 4], one: bool) -> T {
    let c = |k: usize| by_range(masks, coefs.map(|r| f64::from_bits(r[k])));
    let mut p = c(0);
    for k in 1..8 {
        p = p.fma(t, c(k));
    }
    if one {
        p.fma(t, t.lit(1.0))
    } else {
        p
    }
}

pub fn erf<T: Ops>(x: T) -> T {
    let l = |v| x.lit(v);
    let a = x.abs();
    let masks = ERF_RANGES.map(|r| a.lt(l(f64::from_bits(r))));
    // erfc's ranges with a clamped to 6, also an infinity (a NaN stays one)
    let c = l(6.0).min(a);
    let inv = l(1.0).div(c);
    let z = a.mul(a);
    let s = a.sub(l(1.0));
    let t = T::select(masks[0], z, T::select(masks[1], s, inv.mul(inv)));
    let y = erf_poly(masks, t, ERF_R, false).div(erf_poly(masks, t, ERF_S, true));
    let small = a.fma(y, a);
    let middle = l(f64::from_bits(ERX)).add(y);
    // c^2 = h + lo exactly; the exponent loses no digit to the rounding of c^2
    let h = c.mul(c);
    let lo = c.fma(c, neg(h));
    let e = exp(y.sub(l(0.5625)).sub(lo).sub(h));
    let large = e.fnma(inv, l(1.0));
    let r = T::select(masks[1], middle, large);
    signed(T::select(masks[0], small, r), x)
}
