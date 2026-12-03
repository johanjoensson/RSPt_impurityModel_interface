"""The bath fit is warm-started from the previous iteration's fit by default.

``fit_h0`` reads the bath energies of the fit kept in ``solver_wisdom`` and hands them to
rspt2spectra's ``fit_bath`` as a warm start; rspt2spectra keeps the warm fit unless a global search
beats it by more than ``warm_tol`` (the basin-stability itself is tested in rspt2spectra's
``test_warm_start.py``). This pins the wiring: what is seeded when, that the state travels in
``solver_wisdom`` and not the archive, and the audit trail the archive records.
"""

import numpy as np
import pytest

pytest.importorskip("mpi4py")
h5 = pytest.importorskip("h5py")
from mpi4py import MPI  # noqa: E402
from rspt2spectra import FitOptions  # noqa: E402

from impurityModel_interface.h0_fit import fit_h0  # noqa: E402
from impurityModel_interface.wisdom import WisdomStore  # noqa: E402

LABEL = "Ni 1"
W = np.linspace(-5, 5, 351)
EIM = 0.1
Z = W + 1j * (EIM * (1 + 0.5 * np.abs(W) ** 2))


def _hyb(s):
    eb = np.array([-2.0, -1.2, -0.4])
    v = np.array([0.7 * s, 0.7, 0.7 / s]).reshape(-1, 1)
    return np.einsum("bi,wb,bj->wij", v, 1 / (Z[:, None] - eb[None, :]), v)


def _solver_wisdom(n_orb=1, nwisdom=64):
    """RSPt's array for one cluster (one orbital needs a long tail to hold a fit)."""
    return np.zeros((n_orb, n_orb, nwisdom), dtype=complex, order="F")


def _fit(path, wisdom, s, **options):
    """One RSPt call: a fresh store over the same array, as each call builds its own."""
    hyb = _hyb(s)
    options = {"bath_geometry": "star", "fit_unocc": True, **options}
    return fit_h0(
        np.zeros((1, 1)),
        hyb,
        2,
        W,
        EIM,
        FitOptions(**options),
        u4=np.zeros((1, 1, 1, 1), dtype=complex),
        rot_to_spherical=np.eye(1, dtype=complex),
        label=LABEL,
        filename=path,
        wisdom=WisdomStore(wisdom, MPI.COMM_WORLD),
        verbose=False,
        comm=MPI.COMM_WORLD,
    )


def _fit_group(path, it):
    with h5.File(path, "r") as f:
        g = f[f"{LABEL} {it}/Bath fit"]
        return {
            key: g.attrs[key] for key in ("warm start", "cost held", "cost refined", "cost warm", "cost global")
        }, int(f.attrs["last iteration"])


def test_first_iteration_is_cold_and_the_next_is_warm(shared_tmp_path):
    path = shared_tmp_path / "a.h5"
    wisdom = _solver_wisdom()
    _fit(path, wisdom, 1.15)
    audit, last = _fit_group(path, 1)
    assert last == 1
    assert list(audit["warm start"]) == ["cold"]
    assert np.isnan(audit["cost held"][0]) and np.isfinite(audit["cost global"][0])

    _fit(path, wisdom, 1.154)  # a new iteration: new hybridization fingerprint
    audit, last = _fit_group(path, 2)
    assert last == 2
    assert list(audit["warm start"]) == ["held"]
    assert np.isfinite(audit["cost held"][0]) and np.isfinite(audit["cost refined"][0])


def test_cold_fit_ignores_the_previous_fit(shared_tmp_path):
    path = shared_tmp_path / "a.h5"
    wisdom = _solver_wisdom()
    _fit(path, wisdom, 1.15)
    _fit(path, wisdom, 1.154, warm_start=False)
    audit, _ = _fit_group(path, 2)
    assert list(audit["warm start"]) == ["cold"]


def test_freezing_still_holds_the_previous_energies(shared_tmp_path):
    path = shared_tmp_path / "a.h5"
    wisdom = _solver_wisdom()
    first = _fit(path, wisdom, 1.15)
    second = _fit(path, wisdom, 1.3, freeze_bath_energies=True)
    audit, _ = _fit_group(path, 2)
    assert list(audit["warm start"]) == ["frozen"]
    np.testing.assert_allclose(np.unique(np.diag(second.H_bath).round(10)), np.unique(np.diag(first.H_bath).round(10)))


def test_the_same_hybridization_reuses_the_stored_fit(shared_tmp_path, capsys):
    # The DC pass and the self-energy pass of one iteration share one fit; no warm start runs.
    path = shared_tmp_path / "a.h5"
    wisdom = _solver_wisdom()
    first = _fit(path, wisdom, 1.15)
    capsys.readouterr()
    again = _fit(path, wisdom, 1.15)
    out = capsys.readouterr().out
    if MPI.COMM_WORLD.rank == 0:  # only the root reports
        assert "REUSED" in out
    np.testing.assert_array_equal(again.H_bath, first.H_bath)
    with h5.File(path, "r") as f:
        assert int(f.attrs["last iteration"]) == 1


def test_the_dc_and_selfenergy_calls_share_the_fit_without_the_archive(shared_tmp_path, capsys):
    # The state is in solver_wisdom: an archive deleted between the two calls changes nothing.
    path = shared_tmp_path / "a.h5"
    wisdom = _solver_wisdom()
    first = _fit(path, wisdom, 1.15)
    MPI.COMM_WORLD.barrier()
    if MPI.COMM_WORLD.rank == 0:
        path.unlink()
    MPI.COMM_WORLD.barrier()
    capsys.readouterr()
    again = _fit(path, wisdom, 1.15)
    if MPI.COMM_WORLD.rank == 0:
        assert "REUSED" in capsys.readouterr().out
    np.testing.assert_array_equal(again.H_bath, first.H_bath)
    np.testing.assert_array_equal(again.v, first.v)


def test_an_empty_solver_wisdom_starts_cold_even_with_an_archive(shared_tmp_path):
    # Restarting from a sig without our state (or with Nowisdom) is a cold start: the archive of the
    # earlier run is a record, not a source.
    path = shared_tmp_path / "a.h5"
    _fit(path, _solver_wisdom(), 1.15)
    _fit(path, _solver_wisdom(), 1.154)
    audit, _ = _fit_group(path, 2)
    assert list(audit["warm start"]) == ["cold"]


def test_a_solver_wisdom_too_small_for_the_fit_refits(shared_tmp_path, capsys):
    path = shared_tmp_path / "a.h5"
    wisdom = _solver_wisdom(nwisdom=2)
    _fit(path, wisdom, 1.15)
    out = capsys.readouterr().out
    if MPI.COMM_WORLD.rank == 0:
        assert "not kept for the next call: bath fit" in out
    _fit(path, wisdom, 1.15)
    if MPI.COMM_WORLD.rank == 0:
        assert "REUSED" not in capsys.readouterr().out
