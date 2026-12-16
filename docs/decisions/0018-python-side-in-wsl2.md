# 18. The Python side (bindings, harness, hnswlib comparison) runs in WSL2 Ubuntu

Date: 6 Jan 2027 (done 16 Dec 2026) · Status: accepted

## Context

Gate B4 needs a pybind11 module, a Python harness and hnswlib on the same machine. A compiled Python module is a
shared library that must match the interpreter: its minor version (the file suffix encodes it, e.g.
`.cp314-win_amd64.pyd`), its platform and, on Windows, a C/C++ runtime compatible with MSVC, which CPython is built
with. Checked on 16 Dec 2026:

- Windows has Python 3.14.2 and numpy, **no MSVC**, and only GCC 14.2 (MinGW) for C++.
- **hnswlib 0.8.0 is published as source only**: no wheel for any platform, so pip compiles it and on Windows that
  needs MSVC. (numpy, pybind11, pytest and matplotlib do have wheels for Python 3.14.)
- WSL2 Ubuntu 26.04.1 is installed: Python 3.14.4, kernel 6.18, 16 logical CPUs, 11 GiB RAM visible.

## Options

| Option | For | Against |
|---|---|---|
| Visual Studio Build Tools on Windows | Native Windows; the README's numbers are measured there | ~6–8 GB install; a second toolchain only for Python |
| MinGW-built `.pyd` | Uses the compiler we already have | Mixes libstdc++ and MSVC runtimes in one process; not supported by pybind11; failures show up as crashes, not errors |
| Older Python with a wheel (e.g. conda 3.12) | Avoids compiling hnswlib if a wheel exists | Our own module still needs MSVC; hnswlib has no wheels at all for 0.8.0 |
| **WSL2 Ubuntu** | Already installed; GCC and CPython match as on any Linux; hnswlib compiles with the system g++; same OS family as CI's Linux jobs and the `perf` profiling planned for gate B7 | A VM: numbers are not comparable with Windows numbers; a second checkout to keep in step |

## Decision

The C++ library, its Windows build and CI stay as they are. **Everything Python runs in WSL2 Ubuntu**:

- `scripts/setup_wsl.sh` installs the build packages, clones the Windows repo into `~/vector-search-engine`, creates
  `.venv` with the exact versions in `python/requirements.txt`, downloads SIFT-small and runs the full test suite.
- The clone lives on the **Linux file system**: files under `/mnt/c` are reached through a file-sharing protocol
  (9P), and a build's thousands of file operations become several times slower.
- The clone's `origin` is the **Windows repo**: edit and commit on Windows, `git pull` in WSL, push to GitHub from
  Windows. No credentials in the VM.
- **Package versions are pinned**: Ubuntu blocks system-wide pip (PEP 668), and exact versions let the setup and
  its numbers be reproduced.

## Consequences

- **No comparing across environments.** A WSL number is never compared with a Windows number. Ours against hnswlib
  is measured inside WSL, in the same interleaved, pinned (`taskset`) run, and the README says so.
- **Two places to build.** The script re-runs safely (each step skips what is done), so `git pull` and re-running
  it keeps WSL in step.
- **Python 3.14 is new.** If a package breaks on it, the fallback is a venv on an older Python from the deadsnakes
  packages, recorded here as an amendment.
- If Visual Studio Build Tools is installed later, the module can also be built natively; that would be a new ADR,
  not an edit to this one.

## Verified (16 Dec 2026)

- `setup_wsl.sh` on a fresh WSL: GCC 15.2, CMake 4.2.3, Python 3.14.4 (suffix `.cpython-314-x86_64-linux-gnu.so`);
  Release build with **0 warnings** under the project's `-Werror` flags; **128/128 tests** with SIFT-small; hnswlib
  0.8.0 compiled and answers correctly (recall@10 1.0 on 2,000 random vectors at ef 50). Re-run: 9 s, every step
  skipped.
- Planted failures make it exit non-zero: a failing test (8), an impossible pin (1), a compile error (1).
- **Calling WSL from Windows:** `wsl.exe -- bash -lc '...'` joins the arguments and runs them through a second shell,
  which expands `$?` and other variables before the inner bash sees them. My first planted-failure check printed
  "exit 0" for both failures because of this. Use `wsl.exe --exec bash script.sh` (no extra shell) or run commands
  inside WSL.
