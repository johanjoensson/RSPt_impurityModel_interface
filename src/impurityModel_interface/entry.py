"""The door RSPt knocks on: the cffi callback, the raw pointers and the process environment.

Nothing here knows any physics.  :func:`run_impmod_cluster` is what RSPt calls; it wraps the solve in
whatever ``[environment]`` asks for and turns every failure into the ``-1`` RSPt reads as one.
:func:`_run_impmod_ed` turns RSPt's pointers into numpy views and calls :func:`solve.solve`.
"""

import mpi4py

# mpi4py.rc must be set before importing MPI, and OMP_NUM_THREADS before the thread-spawning
# numeric libraries (numpy, h5py), hence the E402 below.
mpi4py.rc.initialize = False
mpi4py.rc.finalize = False
import sys  # noqa: E402
import traceback  # noqa: E402
from os import environ  # noqa: E402

from mpi4py import MPI  # noqa: E402

if "OMP_NUM_THREADS" not in environ:
    print("OMP_NUM_THREADS will be set to 1 from now on!.", file=sys.stderr)
    environ["OMP_NUM_THREADS"] = "1"

import numpy as np  # noqa: E402

try:
    from run_impurityModel import ffi
except ImportError:
    # Not running embedded in RSPt (e.g. unit tests). Provide a stub so that
    # the module can still be imported and the pure python helpers used.
    class _FFIStub:
        @staticmethod
        def def_extern(*args, **kwargs):
            # The real ffi.def_extern takes an optional name and an optional error=; accept
            # and ignore both, so the decorator below keeps working outside the embedding.
            return lambda func: func

        @staticmethod
        def string(*args, **kwargs):
            raise RuntimeError("ffi.string is only available when embedded in RSPt")

        @staticmethod
        def buffer(*args, **kwargs):
            raise RuntimeError("ffi.buffer is only available when embedded in RSPt")

    ffi = _FFIStub()

try:
    import impurityModel.api as _solver_api
    import rspt2spectra as _fit_api
except ImportError as import_error:
    raise ImportError(
        f"Failed to import impurityModel or rspt2spectra under Python "
        f"{sys.version_info.major}.{sys.version_info.minor}: {import_error}\n"
        "impurityModel ships a compiled extension (ManyBodyUtils) built for a "
        "specific Python minor version. If the import above mentions "
        "ManyBodyUtils, rebuild/reinstall impurityModel for this interpreter, "
        "e.g. `pip install --force-reinstall --no-build-isolation "
        "<path-to-impurityModel>`."
    ) from import_error

#: The versions of the two upstream interfaces this wrapper is written against.
EXPECTED_SOLVER_API = 1
EXPECTED_FIT_API = 1
for _name, _module, _expected in (
    ("impurityModel", _solver_api, EXPECTED_SOLVER_API),
    ("rspt2spectra", _fit_api, EXPECTED_FIT_API),
):
    if getattr(_module, "API_VERSION", None) != _expected:
        raise ImportError(
            f"{_name} has API version {getattr(_module, 'API_VERSION', None)!r}, this interface needs "
            f"{_expected}. Rebuild/reinstall {_name} (and the others) for this interpreter."
        )

from impurityModel.api import apply_environment, find_environment_file, load_environment  # noqa: E402

# Version of the ``impmod_field`` record layout; RSPt passes its own value as the last argument
# (``impmod_abi_version`` in ``green_impmod_interface.F90``) and any other value is refused.
# 3 replaced the positional argument list by a table of named fields (see ``rspt_fields``).
from .cluster import ClusterCall  # noqa: E402
from .rspt_fields import ABI_VERSION, FIELD_SIZE, RsptFields  # noqa: E402
from .solve import solve  # noqa: E402


def _run_impmod_ed(rspt_fields, n_fields, abi_version):
    """Wrap RSPt's field table as numpy views and hand the derived arguments to :func:`solve.solve`.

    The only function that touches a cffi handle. Everything the physics needs -- decoded
    strings and aliased numpy arrays -- is produced here, so ``solve`` is plain Python and can be
    called directly from a test.

    The views alias RSPt's memory; they are never copies. The four outputs (``sig``,
    ``sig_real``, ``sig_static``, ``sig_dc``) are written back by in-place assignment, and
    the inputs matter just as much -- the ``comm.Bcast`` calls in ``solve`` write
    *through* ``u4`` and ``hyb`` into RSPt's own memory on non-root ranks. An
    ``np.asarray(..., dtype=complex)`` anywhere below would silently break both, and no
    single-rank test would notice. ``h_dft`` and the operators are copies: they are derived from
    RSPt's cluster and RSPt never reads them back.

    The table is valid only for the duration of this call; nothing may keep a reference to it.
    """
    if abi_version != ABI_VERSION:
        raise RuntimeError(
            f"RSPt called run_impmod_cluster with ABI version {abi_version!r}, this interface implements "
            f"{ABI_VERSION}. Rebuild RSPt (green_impmod_interface.F90) and this library together."
        )
    if ffi.sizeof("impmod_field") != FIELD_SIZE:
        raise RuntimeError(
            f"impmod_field is {ffi.sizeof('impmod_field')} bytes in this library, RSPt builds {FIELD_SIZE}-byte records."
        )
    fields = RsptFields(ffi, rspt_fields, n_fields)
    return solve(ClusterCall.from_fields(fields))


# ``error=-1`` is load bearing. cffi's default for an uncaught exception in a callback is to
# report it as unraisable and return **0**, and RSPt reads 0 as success
# (``green_impmod_interface.F90``: ``if (er .ne. 0) call stopgreen(...)``), so a failed solve
# would let the DMFT loop carry on with a stale ``acluster%sig``. The handler below is what
# normally fires; this is the backstop for anything that escapes it, including a failure
# inside the handler itself.
def bind_rspt_callback():
    """Attach :func:`run_impmod_cluster` to the extern "Python" slot, if import time could not.

    Normally the decorator below does this: RSPt's first call starts the interpreter, cffi
    registers the ``run_impurityModel`` module, and only then does ``embedding_init_code``
    import this package -- so ``from run_impurityModel import ffi`` at the top of this file
    succeeds and the decorator is the real one.

    Anything that imports this package *earlier* breaks that. A ``sitecustomize.py``, a
    ``usercustomize.py`` or a ``.pth`` file on the path runs during ``Py_InitializeEx``,
    before cffi has registered its module, so the import at the top falls back to
    ``_FFIStub`` and the decorator becomes a no-op. cffi then answers every call with
    ``"no code was attached to it yet ... Returning 0"`` -- RSPt reads 0 as a successful
    solve, which is the exact failure this module exists to prevent, arriving by a third
    route that neither ``error=-1`` nor the ``cffi_start_python()`` check in
    ``library_builder.py`` can see.

    ``embedding_init_code`` calls this after the import, when the module is guaranteed to
    exist. It is a no-op on the normal path.
    """
    # Both of these are the point of the function, not an oversight: the module-level import
    # is what failed, so the retry has to be deferred to here, and rebinding the module global
    # is what makes ffi.string/ffi.buffer in _run_impmod_ed resolve to the real handle.
    global ffi  # noqa: PLW0603
    from run_impurityModel import ffi as embedded_ffi  # noqa: PLC0415

    if ffi is embedded_ffi:
        return
    ffi = embedded_ffi
    embedded_ffi.def_extern("run_impmod_cluster_py", error=-1)(run_impmod_cluster)


@ffi.def_extern("run_impmod_cluster_py", error=-1)
def run_impmod_cluster(*args):
    """Entry point RSPt calls, wrapping the solve in whatever ``[environment]`` asks for.

    RSPt configures the solver through two fixed-width strings and a label, and this callback
    has no argument to pass a file path through -- nor are RSPt's own sources ours to change.
    So the input file is found by convention: ``impurityModel.toml`` in the working directory,
    or wherever ``IMPURITYMODEL_INPUT`` points. Only its ``[environment]`` table is read; the
    rest of such a file describes a model, and on this path RSPt supplies the model itself, so
    reading more would create two sources of truth for the same physics.

    Two rules this path needs and the command line does not:

    * The knobs are **restored on the way out**. This callback runs once per cluster label per
      self-consistency iteration, plus again for the double-counting pass, so a knob left set
      would silently carry into the next one.
    * A variable **already set in the environment wins**, and is reported as skipped -- the
      same rule this module already applies to ``OMP_NUM_THREADS`` above. A value someone
      exported in their submit script should not be quietly overridden by a file.
    """
    stdout_save = sys.stdout
    try:
        # The solver runs on MPI_COMM_WORLD, the same communicator RSPt uses throughout; there
        # is deliberately no communicator in the field table (impurityModel hard-codes the
        # world communicator in places, so a sub-communicator would be honoured only partly
        # and hang). mpi4py never initializes MPI here (rc.initialize = False above), so if it
        # does not see MPI as initialized it is bound to a different libmpi than RSPt. Every
        # rank would then think it is rank 0 of 1 -- refuse instead of solving N times over.
        if not MPI.Is_initialized():
            stream = sys.__stderr__ if sys.__stderr__ is not None else stdout_save
            print(
                "impurityModel: mpi4py does not see MPI as initialized, although RSPt initialized "
                "it before calling. mpi4py is probably built against a different MPI library than "
                "RSPt (check LD_LIBRARY_PATH and which libmpi mpi4py links). Returning -1 to RSPt.",
                file=stream,
                flush=True,
            )
            return -1
        comm = MPI.COMM_WORLD
        path = find_environment_file()
        knobs = load_environment(path, comm=comm) if path else {}
        with apply_environment(knobs, override=False) as skipped:
            if knobs and comm.rank == 0:
                print(f"Applying {len(knobs)} tuning knob(s) from {path}.", file=sys.stderr)
                for name in skipped:
                    print(f"  {name}: kept the value already set in the environment.", file=sys.stderr)
            return _run_impmod_ed(*args)
    except BaseException:
        # Diagnostics go to sys.__stderr__, never print(): solve redirects sys.stdout to the
        # per-cluster .out file, so an exception raised while that redirect is live would send
        # the traceback into the file nobody is watching -- or into a closed handle.
        # BaseException, not Exception: a MemoryError or a signal mid-solve must still reach
        # RSPt as a failure rather than as a silent success.
        stream = sys.__stderr__ if sys.__stderr__ is not None else stdout_save
        try:
            rank = MPI.COMM_WORLD.rank
        except Exception:
            rank = "?"
        print("!" * 100, file=stream)
        print(f"impurityModel: unhandled exception on rank {rank}; returning -1 to RSPt.", file=stream)
        traceback.print_exc(file=stream)
        print("!" * 100, file=stream, flush=True)
        return -1
    finally:
        # solve restores sys.stdout itself on every path (redirected_stdout); this is the net
        # for anything that escapes before that context is entered or after it is left.
        if sys.stdout is not stdout_save:
            try:
                sys.stdout.close()
            except Exception:
                pass
            sys.stdout = stdout_save
