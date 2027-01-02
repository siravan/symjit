"""The examples listed in `examples/legacy.sh`, each in its own process.

`legacy.sh` is the list: every `call_real`, `call_complex` and `call_param` line becomes a sub-test that
runs the example with this interpreter (`--dtype=complex128` for `call_complex`, the extra argument for
`call_param`) and expects `<validation passed>` in its output. An example that needs a package missing
here (`symbolica`, `matplotlib`, `scipy`) is skipped, and so is a Symbolica example that an unlicensed
Symbolica refuses to start because an earlier test loaded it into this process. The examples run in a temporary directory (some
write files) and import the package from `SYMJIT_PYTHON_PATH`, else `python/`.

    python -m unittest python/tests/test_legacy.py -v
"""

import os
import re
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
PACKAGE = os.environ.get("SYMJIT_PYTHON_PATH", os.path.join(HERE, ".."))
EXAMPLES = os.path.join(HERE, "..", "..", "examples")
SCRIPT = os.path.join(EXAMPLES, "legacy.sh")
OPTIONAL = ("symbolica", "matplotlib", "scipy")
TIMEOUT = int(os.environ.get("SYMJIT_LEGACY_TIMEOUT", "1800"))
# unlicensed, Symbolica allows one thread per user: a child aborts with this while the suite's own
# process holds it (after test_api's or test_symbanafis' import; seen on macOS)
RESTRICTED = "Cannot start another restricted Symbolica thread"


def cases():
    """(kind, example, extra arguments) for each call line of legacy.sh"""
    out = []
    with open(SCRIPT, encoding="utf-8") as fd:
        for line in fd:
            m = re.match(r'\s*call_(real|complex|param)\s+"([^"]+)"\s*(.*?)\s*$', line)
            if m:
                kind, example, extra = m.groups()
                args = ["--dtype=complex128"] if kind == "complex" else extra.split()
                out.append((kind, example, args))
    return out


@unittest.skipUnless(os.path.exists(SCRIPT), "examples/legacy.sh is not here")
class Legacy(unittest.TestCase):
    def test_examples(self):
        found = cases()
        self.assertTrue(found, "no call lines in legacy.sh")
        # UTF-8 output: examples print non-ASCII (μ), which a piped stdout on Windows (cp1252) cannot encode
        env = dict(os.environ, MPLBACKEND="Agg", PYTHONIOENCODING="utf-8")
        env["PYTHONPATH"] = os.pathsep.join(p for p in (os.path.abspath(PACKAGE), env.get("PYTHONPATH")) if p)
        for kind, example, args in found:
            with self.subTest(example=example, kind=kind, args=" ".join(args)):
                with tempfile.TemporaryDirectory() as tmp:
                    p = subprocess.run([sys.executable, os.path.join(os.path.abspath(EXAMPLES), example), *args],
                                       cwd=tmp, env=env, capture_output=True, encoding="utf-8",
                                       errors="replace", timeout=TIMEOUT)
                missing = re.search(r"No module named '([^'.]+)", p.stderr)
                if missing and missing.group(1) in OPTIONAL:
                    self.skipTest(f"{example} needs {missing.group(1)}")
                if "symbolica" in sys.modules and RESTRICTED in p.stdout + p.stderr:
                    self.skipTest(f"{example}: this process holds the restricted Symbolica's one thread "
                                  "(an earlier test imported it); run test_legacy.py alone")
                self.assertIn("<validation passed>", p.stdout,
                              f"exit {p.returncode}\n{p.stdout[-1500:]}\n{p.stderr[-1500:]}")


if __name__ == "__main__":
    unittest.main()
