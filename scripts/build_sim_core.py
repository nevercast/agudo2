#!/usr/bin/env python3
"""Cross-platform CMake + Ninja build helper for agudo2's C++20 `sim_core` extension.

Works on both Linux (RunPod / GCC / Clang) and Windows (MSVC BuildTools).
Copies the compiled `_sim_core` module directly into `sim_core/` so `import sim_core`
works cleanly from the repository root.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SIM_CORE_DIR = REPO_ROOT / "sim_core"


def _find_windows_vs_env() -> tuple[str | None, str | None]:
    candidates = [
        Path(r"C:\Program Files\Microsoft Visual Studio\2022\Community"),
        Path(r"C:\Program Files\Microsoft Visual Studio\2022\BuildTools"),
        Path(r"C:\Program Files (x86)\Microsoft Visual Studio\2019\BuildTools"),
        Path(r"C:\Program Files (x86)\Microsoft Visual Studio\2019\Community"),
    ]
    for root in candidates:
        vcvars = root / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
        cmake = root / "Common7" / "IDE" / "CommonExtensions" / "Microsoft" / "CMake" / "CMake" / "bin" / "cmake.exe"
        if vcvars.exists():
            return str(vcvars), str(cmake) if cmake.exists() else shutil.which("cmake")
    return None, shutil.which("cmake")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build agudo2 sim_core C++ tests and nanobind module")
    parser.add_argument("--build-dir", type=str, default=str(SIM_CORE_DIR / "build"))
    parser.add_argument("--no-python", action="store_true", help="Skip nanobind Python module")
    parser.add_argument("--no-tests", action="store_true", help="Skip C++ unit test executable")
    parser.add_argument("--run-tests", action="store_true", help="Run C++ unit tests after building")
    parser.add_argument("--clean", action="store_true", help="Remove build directory before configuring")
    args = parser.parse_args()

    build_dir = Path(args.build_dir).resolve()
    if args.clean and build_dir.exists():
        shutil.rmtree(build_dir)

    cmake_args = [
        "-S", str(SIM_CORE_DIR),
        "-B", str(build_dir),
        "-G", "Ninja",
        "-DCMAKE_BUILD_TYPE=Release",
        f"-DAGUDO2_BUILD_PYTHON={'OFF' if args.no_python else 'ON'}",
        f"-DAGUDO2_BUILD_TESTS={'OFF' if args.no_tests else 'ON'}",
        f"-DPython_EXECUTABLE={sys.executable}",
    ]

    if os.name == "nt":
        vcvars, cmake_bin = _find_windows_vs_env()
        if not cmake_bin:
            raise RuntimeError("Could not locate cmake.exe on Windows")
        cmake_args += [
            "-DCMAKE_TRY_COMPILE_CONFIGURATION=Release",
            "-DCMAKE_CXX_FLAGS_DEBUG=/MDd /Z7 /Ob0 /Od /RTC1",
            "-DCMAKE_CXX_FLAGS_RELEASE=/MD /O2 /Ob2 /DNDEBUG",
        ]
        cfg_cmd = subprocess.list2cmdline([cmake_bin, *cmake_args])
        bld_cmd = subprocess.list2cmdline([cmake_bin, "--build", str(build_dir), "--parallel"])
        if vcvars:
            full_cmd = f'call "{vcvars}" && {cfg_cmd} && {bld_cmd}'
        else:
            full_cmd = f"{cfg_cmd} && {bld_cmd}"
        subprocess.run(full_cmd, shell=True, check=True)
    else:
        cmake_bin = shutil.which("cmake")
        if not cmake_bin:
            raise RuntimeError("cmake not found on PATH")
        subprocess.run([cmake_bin, *cmake_args], check=True)
        subprocess.run([cmake_bin, "--build", str(build_dir), "--parallel"], check=True)

    # Copy built extension (.pyd or .so) into sim_core/ package directory
    if not args.no_python:
        copied = False
        for pattern in ("_sim_core*.pyd", "_sim_core*.so"):
            for ext_file in build_dir.glob(pattern):
                dst = SIM_CORE_DIR / ext_file.name
                shutil.copy2(ext_file, dst)
                print(f"Installed extension -> {dst}")
                copied = True
        if not copied:
            raise RuntimeError(f"Built _sim_core extension not found in {build_dir}")

    if args.run_tests and not args.no_tests:
        exe_name = "sim_core_tests.exe" if os.name == "nt" else "sim_core_tests"
        subprocess.run([str(build_dir / exe_name)], check=True)


if __name__ == "__main__":
    main()
