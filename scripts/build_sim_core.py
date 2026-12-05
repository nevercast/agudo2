#!/usr/bin/env python3
"""Cross-platform build helper for agudo2's `sim_core` extensions (v3 Rust+PyO3 & v2 C++20).

Works on both Linux (RunPod / GCC / Clang + Rust/Cargo) and Windows (MSVC + Rust/Cargo).
Copies compiled `_sim_core_v3` / `_sim_core` modules directly into `sim_core/` so
`import sim_core` works cleanly from the repository root.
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
V3_DIR = SIM_CORE_DIR / "v3"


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


def _find_cargo() -> str:
    cargo = shutil.which("cargo")
    if cargo:
        return cargo
    candidates = [
        Path.home() / ".cargo" / "bin" / ("cargo.exe" if os.name == "nt" else "cargo"),
        Path("/workspace/.cache/cargo/bin/cargo"),
        Path("/usr/local/cargo/bin/cargo"),
    ]
    for c in candidates:
        if c.exists():
            return str(c)
    raise RuntimeError("Could not locate `cargo` (Rust toolchain >= 1.95 required for sim_core v3)")


def _build_v3(
    *,
    no_python: bool,
    no_tests: bool,
    run_tests: bool,
    clean: bool,
    offline: bool,
) -> None:
    cargo = _find_cargo()
    manifest = V3_DIR / "Cargo.toml"
    if not manifest.exists():
        raise RuntimeError(f"v3 Cargo.toml not found at {manifest}")

    target_dir = V3_DIR / "target"
    if clean and target_dir.exists():
        shutil.rmtree(target_dir)

    env = os.environ.copy()
    env["PYO3_PYTHON"] = sys.executable

    common_flags = ["--manifest-path", str(manifest), "--release"]
    if (V3_DIR / "Cargo.lock").exists():
        common_flags.append("--locked")
    if offline:
        common_flags.append("--offline")

    if not no_python:
        cmd = [cargo, "build", *common_flags, "--features", "extension-module"]
        subprocess.run(cmd, env=env, check=True)

        release_dir = target_dir / "release"
        if os.name == "nt":
            src = release_dir / "_sim_core_v3.dll"
            dst = SIM_CORE_DIR / "_sim_core_v3.pyd"
        elif sys.platform == "darwin":
            src = release_dir / "lib_sim_core_v3.dylib"
            dst = SIM_CORE_DIR / "_sim_core_v3.so"
        else:
            src = release_dir / "lib_sim_core_v3.so"
            dst = SIM_CORE_DIR / "_sim_core_v3.so"

        if not src.exists():
            raise RuntimeError(f"Built v3 cdylib not found at {src}")
        shutil.copy2(src, dst)
        print(f"Installed v3 extension -> {dst}")

    if run_tests and not no_tests:
        cmd = [cargo, "test", *common_flags, "--no-default-features"]
        subprocess.run(cmd, env=env, check=True)


def _build_v2(
    *,
    build_dir: Path,
    no_python: bool,
    no_tests: bool,
    run_tests: bool,
    clean: bool,
) -> None:
    if clean and build_dir.exists():
        shutil.rmtree(build_dir)

    cmake_args = [
        "-S", str(SIM_CORE_DIR),
        "-B", str(build_dir),
        "-G", "Ninja",
        "-DCMAKE_BUILD_TYPE=Release",
        f"-DAGUDO2_BUILD_PYTHON={'OFF' if no_python else 'ON'}",
        f"-DAGUDO2_BUILD_TESTS={'OFF' if no_tests else 'ON'}",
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

    if not no_python:
        copied = False
        for pattern in ("_sim_core.cpython-*.pyd", "_sim_core.pyd", "_sim_core.cpython-*.so", "_sim_core.so"):
            for ext_file in build_dir.glob(pattern):
                dst = SIM_CORE_DIR / ext_file.name
                shutil.copy2(ext_file, dst)
                print(f"Installed v2 extension -> {dst}")
                copied = True
        if not copied:
            raise RuntimeError(f"Built _sim_core extension not found in {build_dir}")

    if args_run_tests := (run_tests and not no_tests):
        _ = args_run_tests
        exe_name = "sim_core_tests.exe" if os.name == "nt" else "sim_core_tests"
        subprocess.run([str(build_dir / exe_name)], check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build agudo2 sim_core extensions (v3 Rust + v2 C++20)")
    parser.add_argument("--backend", choices=["v3", "v2", "all"], default="v3", help="Which sim_core backend(s) to build")
    parser.add_argument("--build-dir", type=str, default=str(SIM_CORE_DIR / "build"), help="CMake build dir for v2")
    parser.add_argument("--no-python", action="store_true", help="Skip Python extension build")
    parser.add_argument("--no-tests", action="store_true", help="Skip native unit tests")
    parser.add_argument("--run-tests", action="store_true", help="Run native unit tests after building")
    parser.add_argument("--clean", action="store_true", help="Remove target/build directory before configuring")
    parser.add_argument("--offline", action="store_true", help="Pass --offline to cargo (uses local Cargo cache)")
    args = parser.parse_args()

    if args.backend in ("v3", "all"):
        _build_v3(
            no_python=args.no_python,
            no_tests=args.no_tests,
            run_tests=args.run_tests,
            clean=args.clean,
            offline=args.offline,
        )

    if args.backend in ("v2", "all"):
        _build_v2(
            build_dir=Path(args.build_dir).resolve(),
            no_python=args.no_python,
            no_tests=args.no_tests,
            run_tests=args.run_tests,
            clean=args.clean,
        )


if __name__ == "__main__":
    main()
