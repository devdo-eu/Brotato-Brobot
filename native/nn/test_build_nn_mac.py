"""Test of build_nn_mac.sh (macOS build of the brobot_nn kernel).

Run: python3 native/nn/test_build_nn_mac.py. Builds into a temporary directory; skipped when not on macOS or without
clang. On arm64 (Apple Silicon) the library has only the scalar path.
"""
import ctypes
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import unittest

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.path.join(HERE, "build_nn_mac.sh")
MAC = sys.platform == "darwin"
HAVE_CLANG = shutil.which("clang") is not None


@unittest.skipUnless(MAC, "macOS only")
class BuildNnMac(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="nnmac")
        self.addCleanup(shutil.rmtree, self.tmp, True)

    @unittest.skipUnless(HAVE_CLANG, "clang not installed")
    def test_builds_scalar_library_for_host(self):
        out = os.path.join(self.tmp, "out")
        r = subprocess.run(["bash", SCRIPT, out], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        so = os.path.join(out, "brobot_nn.so")
        self.assertTrue(os.path.isfile(so))
        self.assertFalse(os.path.exists(so + ".tmp"))
        self.assertIn(platform.machine(), r.stdout)
        lib = ctypes.CDLL(so)
        lib.mlk_path.restype = ctypes.c_int
        lib.mlk_force.argtypes = [ctypes.c_int]
        lib.mlk_force.restype = ctypes.c_int
        path = lib.mlk_path()
        if platform.machine() == "arm64":
            self.assertEqual(path, 0)
            self.assertEqual(lib.mlk_force(2), 0)
        else:
            self.assertTrue(0 <= path <= 2)

    def test_clang_missing(self):
        r = subprocess.run(["/bin/bash", SCRIPT, os.path.join(self.tmp, "out")], capture_output=True, text=True,
                           env={"PATH": "/nonexistent"})
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("clang not found", r.stderr)
        self.assertIn("xcode-select --install", r.stderr)
        self.assertFalse(os.path.exists(os.path.join(self.tmp, "out")))

    def test_output_dir_required(self):
        r = subprocess.run(["bash", SCRIPT], capture_output=True, text=True)
        self.assertNotEqual(r.returncode, 0)


if __name__ == "__main__":
    unittest.main()
