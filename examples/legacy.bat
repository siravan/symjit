@echo off
rem legacy.sh for Windows: runs the examples and looks for "<validation passed>" in their output.
rem From PowerShell or cmd, with symjit installed (or PYTHONPATH set to the python directory):
rem
rem     .\examples\legacy.bat
rem
rem Set PYTHON to use another interpreter than "python". Keep the list the same as in legacy.sh.

setlocal
if not defined PYTHON set "PYTHON=python"
rem some examples print non-ASCII characters, which a pipe refuses in the default encoding
set "PYTHONIOENCODING=utf-8"
set /a FAILED=0

call :real "pi.py"
call :complex "pi.py"
call :real "pi2.py"
call :complex "pi2.py"
call :real "binom.py"
call :complex "binom.py"
call :real "factorial.py"
call :complex "factorial.py"
call :real "large.py"
call :complex "large.py"
call :real "stress.py"
call :complex "stress.py"
call :real "power.py"
call :complex "power.py"
call :real "sum.py"
call :complex "sum.py"

call :real "identities.py"
call :complex "identities.py"
call :param "identities.py" "--inline_math"
call :param "identities.py" "--dtype=complex128 --inline_math"
call :param "identities.py" "--dtype=complex128 --no-simd --no-fast_complex"
call :param "identities.py" "--dtype=complex128 --inline_math_all"

call :real "transcendentals.py"
call :complex "transcendentals.py"

call :real "nquad.py"
call :real "exponential.py"
call :real "pendulum.py"
call :real "triple.py"
call :real "ionic/ionic.py"
call :complex "ionic/ionic.py"

call :real "symbolica/test_conditionals.py"
call :real "symbolica/run_pi_newton.py"
call :real "symbolica/run_mre_gl15.py"
call :real "symbolica/run_benchmarks.py"

call :param "symbolica/run_nloop.py" "1"
call :param "symbolica/run_nloop.py" "2"
call :param "symbolica/run_nloop.py" "3"

call :real "symbolica/benchmarks.py"
call :real "symbolica/circulant.py"

echo.
if %FAILED%==0 (echo all passed) else (echo %FAILED% failed)
if %FAILED%==0 (exit /b 0) else (exit /b 1)

:real
call :run "%~1 (real)" "%~1" ""
exit /b

:complex
call :run "%~1 (complex)" "%~1" "--dtype=complex128"
exit /b

rem the options in one pair of quotes: cmd splits arguments at "=" too
:param
call :run "%~1 %~2" "%~1" "%~2"
exit /b

:run
"%PYTHON%" "%~dp0%~2" %~3 | findstr /C:"<validation passed>" >nul
if errorlevel 1 goto failed
echo %~1 passed
exit /b

rem (not an if-else block: the ")" of a name such as "pi.py (real)" would end it)
:failed
echo %~1 failed
set /a FAILED+=1
exit /b
