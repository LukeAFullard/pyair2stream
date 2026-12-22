# Fortran reference source: provenance and patch notice

`fortran/upstream/` is a git submodule pointing at the original `air2stream`
Fortran implementation:

- Repository: https://github.com/spiccolroaz/air2stream
- Authors: Sebastiano Piccolroaz and Marco Toffolon (University of Trento)
- License: [Creative Commons Attribution-ShareAlike 3.0](https://github.com/spiccolroaz/air2stream/blob/main/LICENSE)
- Pinned commit: see `.gitmodules` / `git -C fortran/upstream rev-parse HEAD`

**You do not need it to use pyair2stream.** Only the tests and the validation suite
use it, to compare pyair2stream's results with the original program's (see
`tests/fortran_runner.py`, `tests/test_golden.py`, `tests/test_physics_golden.py`, and
checks V1 and V2 in `validation/`).

## Why a patch is needed

The upstream source was written for Intel Fortran on Windows and uses a
couple of Intel-specific extensions that `gfortran` does not implement:

| File | Upstream (Intel Fortran) | Patched (gfortran) | Reason |
|---|---|---|---|
| `AIR2STREAM_READ.f90` | `USE ifport` / `makedirqq(folder)` | commented out / `EXECUTE_COMMAND_LINE('mkdir -p ...')` | `ifport` and `makedirqq` are Intel-only |
| `AIR2STREAM_READ.f90` | `WRITE(2,'(<n_par>(F10.5,1x))')` | `WRITE(2,*)` | angle-bracket repeat-count format specifier is an Intel extension |
| `AIR2STREAM_RUNMODE.f90` | `form='binary'` | `form='unformatted',access='stream'` | `form='binary'` is an Intel extension; the ISO Fortran equivalent is stream access |
| `AIR2STREAM_SUBROUTINES.f90` | `WRITE(11,'(<n_par>(f10.6,1x))')` | `WRITE(11,*)` | same angle-bracket format issue |

These changes concern only how files are read and written, so that the program compiles
with another compiler. They do not touch the model's equations or numerical methods.
`tests/fortran_runner.py` applies them by search and replace when the tests run. The
submodule's own files are never modified.

This satisfies the CC BY-SA "clearly label changes" requirement for
adaptations of the licensed work: the changes are isolated, documented here,
and never presented as the original.

## Updating the pinned commit

If you want to track a newer upstream commit:

```bash
cd fortran/upstream
git fetch
git checkout <new-commit-sha>
cd ../..
git add fortran/upstream
```

Then re-run the test suite. If upstream has changed any of the target lines,
the script stops with a `RuntimeError` (see `_build_fortran_binary` in
`tests/fortran_runner.py`) instead of compiling something different. The replacement
patterns then need updating by hand.
