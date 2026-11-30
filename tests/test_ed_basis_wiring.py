"""``ed_basis``: the solver works in ``Q_fit @ R`` and everything it returns comes back to RSPt's basis.

A d shell whose hybridization and local Hamiltonian are diagonal in a random orbital basis: the
fitting basis (no Coulomb budget) is that random basis, in which the Slater-like interaction is far
denser than ``u_densify`` allows, so the ED stage must rotate away from it.  ``calc_selfenergy`` is
replaced by a spy that returns a known matrix expressed in the solver basis it was handed, so no ED
runs; the bath fit and the archive are real.
"""

import sys

import h5py as h5
import numpy as np
import pytest

pytest.importorskip("mpi4py")
from fake_cluster import call_from_arrays
from rspt2spectra.fit_basis import build_angular_momentum_operators
from rspt2spectra.utils import count_u_terms, rotate_4index_U, rotate_matrix

from impurityModel_interface import archive, solve

L = 2
N = 2 * (2 * L + 1)
N_IW = 4


@pytest.fixture(autouse=True)
def restore_stdout():
    saved = sys.stdout
    yield
    if sys.stdout is not saved:
        try:
            sys.stdout.close()
        except Exception:
            pass
    sys.stdout = saved


def _quadrupole_u4():
    """SO(3)-invariant quadrupole-quadrupole interaction in the complex harmonics (RSPt's basis here)."""
    ops = [np.kron(np.eye(2), a) for a in build_angular_momentum_operators(L)]
    L2 = sum(a @ a for a in ops)
    U = np.zeros((N,) * 4, dtype=complex)
    for a in range(3):
        for b in range(3):
            Q = 0.5 * (ops[a] @ ops[b] + ops[b] @ ops[a]) - (a == b) * L2 / 3
            U += 0.01 * np.einsum("ik,jl->ijkl", Q, Q)
    return U


def _problem(seed=5):
    rng = np.random.default_rng(seed)
    G, _ = np.linalg.qr(rng.normal(size=(5, 5)) + 1j * rng.normal(size=(5, 5)))
    G = np.kron(np.eye(2), G)  # spin-diagonal, orbitally random
    w = np.linspace(-1.5, 1.5, 241)
    eim = 0.05
    levels = np.tile(np.array([-0.4, -0.3, -0.2, -0.1, -0.05]), 2)
    eps = np.tile(np.array([0.05, 0.1, 0.15, 0.2, 0.25]), 2)
    hyb_diag = np.array([0.04 / (x + 1j * eim - levels) for x in w])
    hyb = np.einsum("ij,wj,kj->wik", G, hyb_diag, G.conj())
    H = G @ np.diag(eps) @ G.conj().T
    return H, hyb, w, eim


def _solve(tmp_path, monkeypatch, solver_line, sigma_rspt):
    monkeypatch.chdir(tmp_path)
    H, hyb, w, eim = _problem()
    seen = {}

    def calc_selfenergy(model, meshes, basis, solver, **kwargs):
        corr_to_solver = model.rot_to_spherical.conj().T  # corr_to_spherical is the identity
        seen["corr_to_solver"] = corr_to_solver
        seen["u4"] = model.u4 if hasattr(model, "u4") else None
        s = rotate_matrix(sigma_rspt, corr_to_solver)
        return {
            "sigma_static": s,
            "sigma": np.broadcast_to(s, (N_IW, N, N)).copy(),
            "sigma_real": np.broadcast_to(s, (len(meshes.w), N, N)).copy(),
            "thermal_rho": np.zeros((N, N)),
            "rhos": np.zeros((1, N, N)),
            "gs_matsubara": None,
            "gs_realaxis": None,
        }

    monkeypatch.setattr(solve, "calc_selfenergy", calc_selfenergy)
    arrays = dict(
        h_dft=np.asfortranarray(H),
        u4=np.asfortranarray(_quadrupole_u4()),
        hyb=np.asfortranarray(np.moveaxis(hyb, 0, -1)),
        iw=np.linspace(0.1, 1.0, N_IW),
        w=w,
        sig=np.zeros((N, N, N_IW), order="F", dtype=complex),
        sig_real=np.zeros((N, N, len(w)), order="F", dtype=complex),
        sig_static=np.zeros((N, N), order="F", dtype=complex),
        sig_dc=np.zeros((N, N), order="F", dtype=complex),
    )
    call = call_from_arrays(
        label="t",
        solver_line=solver_line,
        dc_line="occ 3",
        task="selfenergy",
        corr_to_spherical_in=np.asfortranarray(np.eye(N, dtype=complex)),
        eim=eim,
        tau=0.01,
        verbosity=0,
        **arrays,
    )
    assert solve.solve(call) == 0
    return arrays, seen


def _stored(name):
    with h5.File(archive.FILENAME, "r") as f:
        group = f[archive._group_name("t", f.attrs["last iteration"])]
        return np.asarray(group[name])


def _hermitian(seed):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))
    return 0.1 * (a + a.conj().T)


def test_separate_ed_basis_rotates_away_and_sigma_comes_back(tmp_path, monkeypatch):
    sigma = _hermitian(1)
    arrays, seen = _solve(tmp_path, monkeypatch, "3 2 star", sigma)
    fit, ed, corr = _stored("fit_rotation"), _stored("ed_rotation"), _stored("corr_to_solver")
    assert np.allclose(corr, fit @ ed)
    assert np.allclose(seen["corr_to_solver"], corr)
    assert np.max(np.abs(ed - np.eye(N))) > 1e-3  # the ED basis is not the fitting basis
    u4 = _quadrupole_u4()
    budget = 2.0 * count_u_terms(u4)
    assert count_u_terms(rotate_4index_U(u4, fit)) > budget  # the fit basis alone is too dense
    assert count_u_terms(rotate_4index_U(u4, corr)) <= budget
    # Sigma, handed back in the solver basis, reaches RSPt in its own basis whatever R is
    assert np.allclose(arrays["sig_static"], sigma, atol=1e-10)
    assert np.allclose(arrays["sig"][:, :, 0], sigma, atol=1e-10)


def test_ed_basis_fit_solves_in_the_fitting_basis(tmp_path, monkeypatch):
    sigma = _hermitian(2)
    arrays, _ = _solve(tmp_path, monkeypatch, "3 2 star ed_basis fit", sigma)
    assert np.allclose(_stored("ed_rotation"), np.eye(N))
    assert np.allclose(_stored("corr_to_solver"), _stored("fit_rotation"))
    u4 = _quadrupole_u4()
    assert count_u_terms(rotate_4index_U(u4, _stored("corr_to_solver"))) <= 2.0 * count_u_terms(u4)
    assert np.allclose(arrays["sig_static"], sigma, atol=1e-10)
