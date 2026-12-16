import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def test_libomp_dependencies():
    spec = importlib.util.spec_from_file_location("unify_libomp", SCRIPTS / "unify_libomp.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    output = """/tmp/libomp.dylib:
    @rpath/libomp.dylib (compatibility version 5.0.0, current version 5.0.0)
    @loader_path/.dylibs/libomp.dylib (compatibility version 5.0.0, current version 5.0.0)
    /usr/lib/libc++.1.dylib (compatibility version 1.0.0, current version 1900.180.0)
    @rpath/libomp5.dylib (compatibility version 5.0.0, current version 5.0.0)
"""
    assert module.libomp_dependencies(output) == [
        "@rpath/libomp.dylib",
        "@loader_path/.dylibs/libomp.dylib",
    ]


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS OpenMP runtime check")
def test_single_openmp_runtime():
    env = os.environ.copy()
    env.pop("OMP_NUM_THREADS", None)
    result = subprocess.run(
        [sys.executable, str(SCRIPTS / "check_libomp.py")],
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, result.stdout + result.stderr
