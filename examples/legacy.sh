if [ -n "${BASH_VERSION:-}" ]; then
  SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null 2>&1 && pwd)"
elif [ -n "${ZSH_VERSION:-}" ]; then
  SCRIPT_DIR="${${(%):-%x}:A:h}"
else
  SCRIPT_DIR="$(cd -- "$(dirname -- "$0")" >/dev/null 2>&1 && pwd)"
fi

function call_real() {
    if python "$SCRIPT_DIR/$1" | grep -q "<validation passed>"; then
        echo "$1 (real) passed"
    else
        echo "$1 (real) failed"
        return 1
    fi
}

function call_complex() {
    if python "$SCRIPT_DIR/$1" --dtype=complex128 | grep -q "<validation passed>"; then
        echo "$1 (complex) passed"
    else
        echo "$1 (complex) failed"
        return 1
    fi
}

function call_param() {
    if python "$SCRIPT_DIR/$1" "${@:2}" | grep -q "<validation passed>"; then
        echo "$* passed"
    else
        echo "$* failed"
        return 1
    fi
}

call_real "pi.py"
call_complex "pi.py"
call_real "pi2.py"
call_complex "pi2.py"
call_real "binom.py"
call_complex "binom.py"
call_real "factorial.py"
call_complex "factorial.py"
call_real "large.py"
call_complex "large.py"
call_real "stress.py"
call_complex "stress.py"
call_real "power.py"
call_complex "power.py"
call_real "sum.py"
call_complex "sum.py"

call_real "identities.py"
call_complex "identities.py"
call_param "identities.py" --inline_math
call_param "identities.py" --dtype=complex128 --inline_math
call_param "identities.py" --dtype=complex128 --no-simd --no-fast_complex
call_param "identities.py" --dtype=complex128 --inline_math_all

call_real "transcendentals.py"
call_complex "transcendentals.py"

call_real "nquad.py"
call_real "exponential.py"
call_real "pendulum.py"
call_real "triple.py"
call_real "ionic/ionic.py"
call_complex "ionic/ionic.py"

call_real "symbolica/test_conditionals.py"
call_real "symbolica/run_pi_newton.py"
call_real "symbolica/run_mre_gl15.py"
call_real "symbolica/run_benchmarks.py"

call_param "symbolica/run_nloop.py" 1
call_param "symbolica/run_nloop.py" 2
call_param "symbolica/run_nloop.py" 3

call_real "symbolica/benchmarks.py"
call_real "symbolica/circulant.py"
