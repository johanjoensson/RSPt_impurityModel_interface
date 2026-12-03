# RSPt_impurityModel_interface
Interface for running impurityModel from RSPt

## Responsibilities
This package is glue only: it marshals RSPt's Fortran arrays through CFFI
(views, no copies), rotates between the correlated and CF bases, parses the
solver line, keeps its state between calls in RSPt's `solver_wisdom` (bath-fit
reuse between the DC and Σ passes of one DMFT step, the warm start, the DC
damping anchor), writes the HDF5 archive as a record, and drives MPI. The physics lives upstream:
[rspt2spectra](https://github.com/johanjoensson/rspt2spectra) owns everything
from the hybridization function to the non-interacting Hamiltonian h0 (block
partitioning, bath fitting, bath geometries), and
[impurityModel](https://github.com/johanjoensson/impurityModel) owns the
many-body ED solve (self-energy, double counting) behind its stable
`impurityModel.api` façade. The two upstream packages are independent of each
other; this wrapper is their only meeting point.

It does not contain option lists, fit logic or numerical decisions: the fit options
come from `rspt2spectra.parse_fit_tokens`, the solver options from
`impurityModel.api.parse_option_tokens`, and the solver line only adds the leading
`N0 nBaths`.

## Layout
| Module | Job |
|---|---|
| `entry.py` | what RSPt calls (`run_impmod_cluster`): CFFI stub and callback, `[environment]` file |
| `rspt_fields.py` | RSPt's cluster as a `name -> numpy view` mapping (decoding only) |
| `cluster.py` | `ClusterCall.from_fields`: `h_dft`, the rotation, the shell layout (`Shells`), the operators and the output views (`Outputs`) derived from that mapping; the task (`dc`, `selfenergy`, `spectra`) |
| `problem.py` | `prepare_problem`: fit, model and reports for one call; `Problem` |
| `solve.py` | `solve(call)` and the tasks: `run_double_counting`, `run_selfenergy`, `run_spectra` |
| `h0_fit.py` | Δ(ω) to h0 through rspt2spectra, with bath-fit reuse and warm start |
| `solver_line.py`, `dc_line.py` | the two line grammars RSPt passes |
| `double_counting.py` | DC criterion dispatch and damping |
| `wisdom.py` | the state one call hands to the next (fit, DC, sector, cap), kept in RSPt's `solver_wisdom` and saved with `sig` |
| `archive.py` | the only module that touches HDF5: a write-only record of each iteration's problem and results |
| `mpi.py` | decide on rank 0, broadcast, re-raise everywhere |

The rationale for the double-counting criteria is in `doc/double_counting.md`.

## The RSPt boundary (ABI 3)
RSPt does not pass its arrays one by one. `green_impmod_interface.F90` builds a table of
`impmod_field` records (name, pointer, kind, rank, item size, shape; declared in
`src/run_impurityModel.h`, 128 bytes) with one record per component of its `clustertype`, under
its Fortran name (`ham`, `harm2corr`, `observables%ms`, `symm(3)%rep`, ...), plus the call
context under `ctx%` (`ctx%u4`, `ctx%hyb`, `ctx%green_mu`, `ctx%wmsl`, `ctx%emesh`, ...), and calls
`run_impmod_cluster(fields, n_fields, abi_version)`. Nothing is copied; the views are valid only
during the call. To read another field of the cluster, register it in the Fortran and look it up
by name in Python -- the signature never changes again, and `abi_version` only versions the record
layout. Fields RSPt did not allocate are absent. Only `sig`, `sig_real`, `sig_static`, `sig_dc`,
`ctx%u4` and `ctx%hyb` are writable views.

## Tests
`OMP_NUM_THREADS=1 pytest` from the repository root (`pyproject.toml` puts `src` on the
path, so the source tree is tested, never an installed copy). `tests/interface_test.py`
replays an archive when `IMPMOD_INTERFACE_TEST_DATA` points at one.

## Supported orbital representations
RSPt can define the correlated orbitals in spherical harmonics, crystal-field
(cubic) combinations — including subsets of a shell such as t2g or eg only —
user supplied `Irr` projections, and the relativistic JJ basis, with or
without spin polarization and spin-orbit coupling. The wrapper handles all of
these: RSPt sends the rotation matrices with one spin block when the
calculation is neither spin polarized nor relativistic (`nspmat = 1`), and the
wrapper duplicates that block onto both spins (`reconstruct_corr_to_spherical`
in `solve.py`); otherwise the matrices are used as received. RSPt's
`corr_to_cf` is accepted but not used: the fitting basis is chosen from the
hybridization function, `h_dft` and the Coulomb tensor as RSPt sends them, and
the archive stores the rotation from it back to RSPt's basis as
`corr_to_solver`. The impurityModel ED
solver requires the cluster to contain exactly one correlated orbital set and
nothing else. When the correlated set spans only part of a shell, the
rotation to spherical harmonics is rectangular and impurityModel skips the
L/S/J observables (everything else, including the self-energy and double
counting, is unaffected).

## Requirements
The idea is that all python requirements will be installed as part of the CMake
configuration. It is usually a good idea to set up some form of virtual
environment (or conda, or miniconda, or ...) for managing the python
environment.

Note that `impurityModel` ships a compiled extension (`ManyBodyUtils`) built
for a specific Python minor version. If you switch Python versions (e.g.
3.13 -> 3.14), reinstall/rebuild `impurityModel` for the new interpreter,
otherwise importing this interface fails with an `ImportError` mentioning
`ManyBodyUtils`.

## Build instructions
To build the shared library `libimpurityModel_interface.so` first generate all
the files, and update your python environment with the command
`cmake -B build -S .`, then build the library `cmake --build build`. The shared
library, `libimpurityModel_interface.so` is in the `build` directory. Recompile
RSPt, add `-DEXTERNAL_ED` flag to `FCPPFLAGS` and `CPPFLAGS` and link with this
library (`-limpurityModel_interface`).

To build the threaded version of `impurityModel`, configure with
`-DPARALLEL_IMPURITYMODEL=ON`, i.e.
`cmake -B build -S . -DPARALLEL_IMPURITYMODEL=ON`. This sets
`IMPURITYMODEL_PARALLEL=1` when `impurityModel` is built during
`cmake --build build`.

`impurityModel` is built in its optimized `release` mode by default. Choose the
mode with `-DIMPURITYMODEL_BUILD=release|debug|safe` (passed on as the
`IMPURITYMODEL_BUILD` environment variable); `-DCMAKE_BUILD_TYPE=Debug` makes
`debug` the default. Use `safe` for builds shared across heterogeneous cluster
nodes, since `release` compiles with `-march=native`. The value is cached, so
to change it in an existing build directory pass `-DIMPURITYMODEL_BUILD=...`
explicitly.

By default `impurityModel` and `rspt2spectra` are installed from GitHub, which
replaces any local editable installs in the environment. To develop against
local checkouts instead, configure with `-DEDITABLE_DEPS=ON`, e.g.
```
cmake -B build -S . -DEDITABLE_DEPS=ON \
      -DIMPURITYMODEL_SOURCE_DIR=$HOME/src/impurityModel \
      -DRSPT2SPECTRA_SOURCE_DIR=$HOME/src/rspt2spectra
```
Both are then installed with `pip install --editable`, and the interface itself
with `--no-deps` so the GitHub copies are not pulled back in. The source
directories default to `dependencies/impurityModel` and
`dependencies/rspt2spectra`; a directory that does not exist is cloned from
`IMPURITYMODEL_GIT_URL` / `RSPT2SPECTRA_GIT_URL` (the forks by default) at
configure time.
