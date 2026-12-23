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
    let l = |v| x.lit(v);
    let (s, c) = sin_cos(y);
    let (sh, ch, q) = sinh_cosh(x);
    let (sh, s, k) = scaled(sh, s);
    let large = l(LARGE).lt(x.abs());
    let d = T::select(large, ch, sh.fma(sh, s.mul(s)));
    let k = T::select(large, q.mul(l(4.0)), k);
    let im = s.mul(c).div(d).mul(k);
    let re = T::select(large, signed(l(1.0), x), sh.mul(ch).div(d).mul(k));
    (re, neg(im))
}

/// (cosh x cos y - i sinh x sin y) / (sinh^2 x + cos^2 y); for large x, (cos y -+ i sin y) / cosh x
pub fn cplx_sech<T: Ops>(x: T, y: T) -> (T, T) {
    let l = |v| x.lit(v);
    let (s, c) = sin_cos(y);
    let (sh, ch, _) = sinh_cosh(x);
    let large = l(LARGE).lt(x.abs());
    let d = T::select(large, ch, sh.fma(sh, c.mul(c)));
    let a = T::select(large, l(1.0), ch);
    let b = T::select(large, signed(l(1.0), x), sh);
    (a.mul(c).div(d), neg(b.mul(s).div(d)))
}

/// (sinh x cos y - i cosh x sin y) / (sinh^2 x + sin^2 y); for large x, (+-cos y - i sin y) / cosh x
pub fn cplx_csch<T: Ops>(x: T, y: T) -> (T, T) {
    let l = |v| x.lit(v);
    let (s, c) = sin_cos(y);
    let (sh, ch, _) = sinh_cosh(x);
    let (sh, s, k) = scaled(sh, s);
    let large = l(LARGE).lt(x.abs());
    let d = T::select(large, ch, sh.fma(sh, s.mul(s)));
    let a = T::select(large, l(1.0), ch);
    let b = T::select(large, signed(l(1.0), x), sh);
    (b.mul(c).div(d).mul(k), neg(a.mul(s).div(d).mul(k)))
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

/// (f^2/2, s (f^2/2 + R))
#[allow(clippy::excessive_precision)] // fdlibm's coefficients, as published
fn log_kernel<T: Ops>(f: T) -> (T, T) {
    let hfsq = f.mul(f).mul(f.lit(0.5));
    let s = f.div(f.add(f.lit(2.0)));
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
    let r = z.fma(horner(w, &odd), w.mul(horner(w, &even)));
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

/// atan2(y, x), with the signs of zeros, for parts below 2^1023: n pi/4 +- atan(t) with t in
/// [-0.4143, 0.4143] and fdlibm's polynomial
#[allow(clippy::excessive_precision)]
fn atan2<T: Ops>(y: T, x: T) -> T {
    let l = |v| x.lit(v);
    let (ax, ay) = (x.abs(), y.abs());
    let (a, b) = (ax.min(ay), ax.max(ay));
    let mid = b.mul(l(SQRT_2 - 1.0)).lt(a);
    let den = T::select(mid, a.add(b), b).max(l(f64::from_bits(1))); // (0 / 0 is 0 here)
    let t = T::select(mid, a.sub(b), a).div(den);
    let z = t.mul(t);
    let p = horner(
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
    );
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

/// sin(r + y), fdlibm's minimax polynomial
fn sin_kernel<T: Ops>(r: T, y: T) -> T {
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
    r.sub(v.fnma(r.lit(-1.66666666666666324348e-01), a))
}

/// cos(r + y), fdlibm's
fn cos_kernel<T: Ops>(r: T, y: T) -> T {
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
    w.add(z.mul(z).fma(p, r.fnma(y, e)))
}

/// s, c, -s, -c for n mod 4 = 0, 1, 2, 3 (|n| < 2^41). The bits of n: pow2i(1024 n - 1023) has bit 1
/// of n as its sign, and bit 0 as the top bit of its exponent, which 2.0 is alone.
fn by_quadrant<T: Ops>(n: T, s: T, c: T) -> T {
    let t = n.fma(n.lit(1024.0), n.lit(-1023.0)).pow2i();
    let odd = n.lit(0.0).lt(t.and(n.lit(2.0)));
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
