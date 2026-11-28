#!/usr/bin/env python3
"""Python-side tests for the `pyo3` feature (src/python.rs).

Builds the crate as a Python extension for the interpreter running this script
(`cargo rustc --lib --crate-type cdylib --features pyo3`, PYO3_PYTHON = this
interpreter), imports it as `alice_ml`, checks that every name the module registers is
exported, and checks the element-wise ops, the ternary matrix-vector products
and the BitNet b1.58 quantizer against numpy / integer arithmetic written out
below (not computed by the crate). Needs numpy.

The extension is built in the debug profile on purpose: debug assertions make
pyo3 abort on a misaligned pyclass (contents aligned above CPython's 16 bytes),
which a release build would run as silent undefined behaviour (src/python.rs
also asserts the alignment of every pyclass at compile time).

Usage: python3 scripts/test_python_bindings.py
Exit 1 when the build fails, when a test fails or when no test ran.
"""

from __future__ import annotations

import importlib.util
import math
import os
import pathlib
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
MODULE = None  # set by load_module()


def build_extension() -> pathlib.Path:
    env = dict(os.environ)
    env["PYO3_PYTHON"] = sys.executable
    target_dir = pathlib.Path(env.get("CARGO_TARGET_DIR", ROOT / "target"))
    cmd = ["cargo", "rustc", "--lib", "--crate-type", "cdylib", "--features", "pyo3"]
    profile = "debug"
    if sys.platform == "darwin":
        # the interpreter provides the Python symbols at import time; maturin passes the same
        # two arguments (a dependency's build script cannot add link arguments to this cdylib)
        cmd += ["--", "-C", "link-arg=-undefined", "-C", "link-arg=dynamic_lookup"]
    print("+", " ".join(cmd), f"(PYO3_PYTHON={sys.executable})", flush=True)
    subprocess.run(cmd, cwd=ROOT, env=env, check=True)
    out = target_dir / profile
    for name in ("libalice_ml.so", "libalice_ml.dylib", "alice_ml.dll"):
        if (out / name).is_file():
            return out / name
    raise SystemExit(f"no extension library found in {out}")


def load_module(lib: pathlib.Path, workdir: pathlib.Path):
    suffix = ".pyd" if sys.platform == "win32" else ".so"
    dest = workdir / f"alice_ml{suffix}"
    shutil.copyfile(lib, dest)
    spec = importlib.util.spec_from_file_location("alice_ml", dest)
    if spec is None or spec.loader is None:
        raise SystemExit(f"cannot load {dest}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


import numpy as np

EXPORTED = [
    "TernaryWeight", "TernaryWeightKernel", "QuantStats",
    "add", "sub", "scale", "relu", "softmax", "sum", "mean", "max", "min",
    "quantize", "quantize_sparse", "dequantize", "quantization_error",
]

OUT, IN = 3, 37  # 37 inputs: not a multiple of 4 (packing) or 32 (bitplanes)
RNG = np.random.default_rng(20261128)
TERNARY = RNG.integers(-1, 2, size=OUT * IN).astype(np.int8)
X = RNG.integers(-8, 9, size=IN).astype(np.float32)  # small integers: every product and sum is exact in f32


def reference_matvec(values: np.ndarray, x: np.ndarray, scale: float = 1.0) -> list[float]:
    w = values.astype(np.int64).reshape(OUT, IN)
    return [float(np.float32(int(v)) * np.float32(scale)) for v in w @ x.astype(np.int64)]


class ExportTests(unittest.TestCase):
    def test_every_registered_name_is_exported(self):
        self.assertEqual([n for n in EXPORTED if not hasattr(MODULE, n)], [])


class ElementwiseTests(unittest.TestCase):
    A = np.array([1.5, -2.25, 0.0, 3.0, -0.5], dtype=np.float32)
    B = np.array([0.5, 0.25, -1.0, -3.0, 2.0], dtype=np.float32)

    def test_add_sub_scale_relu(self):
        self.assertEqual(MODULE.add(self.A, self.B).tolist(), (self.A + self.B).tolist())
        self.assertEqual(MODULE.sub(self.A, self.B).tolist(), (self.A - self.B).tolist())
        self.assertEqual(MODULE.scale(self.A, 2.0).tolist(), (self.A * np.float32(2.0)).tolist())
        self.assertEqual(MODULE.relu(self.A).tolist(), np.maximum(self.A, 0).tolist())

    def test_reductions(self):
        self.assertEqual(MODULE.sum(self.A), 1.75)
        self.assertEqual(MODULE.max(self.A), 3.0)
        self.assertEqual(MODULE.min(self.A), -2.25)
        self.assertAlmostEqual(MODULE.mean(self.A), 0.35, places=6)

    def test_length_mismatch_raises(self):
        with self.assertRaises(ValueError):
            MODULE.add(self.A, self.B[:4])

    def test_softmax(self):
        x = np.array([1.0, 2.0, 3.0, -1.0], dtype=np.float32)
        e = np.exp(x.astype(np.float64) - 3.0)
        expect = e / e.sum()
        got = MODULE.softmax(x)
        self.assertEqual(got.dtype, np.float32)
        for g, r in zip(got.tolist(), expect.tolist()):
            self.assertAlmostEqual(g, r, delta=2e-7)


class TernaryTests(unittest.TestCase):
    def test_weight_matvec_is_the_integer_product(self):
        tw = MODULE.TernaryWeight(TERNARY, OUT, IN)
        self.assertEqual((tw.out_features, tw.in_features), (OUT, IN))
        self.assertEqual(tw.matvec(X).tolist(), reference_matvec(TERNARY, X, tw.scale))

    def test_kernel_matvec_is_the_integer_product(self):
        k = MODULE.TernaryWeightKernel(TERNARY, OUT, IN)
        self.assertEqual((k.out_features, k.in_features), (OUT, IN))
        self.assertEqual(k.matvec(X).tolist(), reference_matvec(TERNARY, X))
        k2 = MODULE.TernaryWeightKernel.from_weight(MODULE.TernaryWeight(TERNARY, OUT, IN))
        self.assertEqual(k2.matvec(X).tolist(), reference_matvec(TERNARY, X))

    def test_dequantize_returns_the_values_times_scale(self):
        tw = MODULE.TernaryWeight(TERNARY, OUT, IN)
        self.assertEqual(MODULE.dequantize(tw).tolist(), (TERNARY.astype(np.float32) * np.float32(tw.scale)).tolist())

    def test_wrong_length_raises(self):
        for cls in (MODULE.TernaryWeight, MODULE.TernaryWeightKernel):
            with self.subTest(cls=cls.__name__), self.assertRaises(ValueError):
                cls(TERNARY[:-1], OUT, IN)


class QuantizeTests(unittest.TestCase):
    def test_bitnet_b158_rule(self):
        w = np.array([0.9, -0.05, 0.4, -1.3, 0.02, 0.6, -0.45, 0.1, 2.0, -0.7, 0.3, -0.2], dtype=np.float32)
        tw, stats = MODULE.quantize(w, 3, 4)
        gamma = np.float32(np.abs(w).sum(dtype=np.float32) * (np.float32(1.0) / np.float32(len(w))))
        q = np.clip(np.trunc(w / gamma + np.copysign(np.float32(0.5), w)), -1, 1).astype(np.int8)
        self.assertAlmostEqual(stats.scale, float(gamma), delta=1e-6)
        self.assertEqual((stats.plus_count, stats.minus_count, stats.zero_count),
                         (int((q == 1).sum()), int((q == -1).sum()), int((q == 0).sum())))
        self.assertEqual(MODULE.dequantize(tw).tolist(), (q.astype(np.float32) * np.float32(stats.scale)).tolist())

    def test_quantize_length_mismatch_raises(self):
        with self.assertRaises(ValueError):
            MODULE.quantize(np.zeros(5, dtype=np.float32), 2, 3)


def main() -> int:
    global MODULE
    print(f"python {sys.version.split()[0]} ({sys.executable})", flush=True)
    lib = build_extension()
    with tempfile.TemporaryDirectory() as tmp:
        MODULE = load_module(lib, pathlib.Path(tmp))
        suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
        result = unittest.TextTestRunner(verbosity=2).run(suite)
    if result.testsRun == 0:
        print("no test ran", file=sys.stderr)
        return 1
    print(f"python bindings: {result.testsRun} tests, {len(result.failures)} failures, {len(result.errors)} errors")
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(main())
