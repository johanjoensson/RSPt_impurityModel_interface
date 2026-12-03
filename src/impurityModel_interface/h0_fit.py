"""The impurity Hamiltonian h0 for one call: rspt2spectra fits it, this module reuses what it can.

The fit itself (basis, partition, bath, geometry) is rspt2spectra's.  What is the wrapper's is the
reuse across the two calls RSPt makes per iteration -- the DC search and the self-energy solve must
run on the *same* bath fit -- and the seed for the next iteration's warm start.  Both come from the
fit kept in RSPt's ``solver_wisdom`` (:mod:`impurityModel_interface.wisdom`); the archive only
records each new fit.
"""

from dataclasses import dataclass

import numpy as np
from rspt2spectra.block_structure import project_to_blocks
from rspt2spectra.ed_basis import choose_ed_basis
from rspt2spectra.h0 import assemble_h0, bath_fit_fingerprint, fit_bath, fit_window, prepare_hyb_fit
from rspt2spectra.plot import plot_hyb_fit
from rspt2spectra.utils import count_u_terms, rotate_4index_U, rotate_matrix

from . import archive
from .mpi import on_root
from .wisdom import BathRecord, WisdomStore


@dataclass
class FittedH0:
    """The fitted blocks, in the basis the fit started from, RSPt's correlated basis (rotate with ``rotation``)."""

    H_imp: np.ndarray
    impurity_indices: list
    valence_bath_indices: list
    conduction_bath_indices: list
    v: np.ndarray
    H_bath: np.ndarray
    #: The full one-particle solver matrix (impurity + bath).
    H_solver: np.ndarray
    #: ``Q``: columns are the fitting orbitals in the input basis.  ``Q^dagger H_imp Q`` and
    #: ``v Q`` are exactly block diagonal; in the input basis the neglected couplings are spread
    #: over all orbitals.
    rotation: np.ndarray
    block_structure: object
    #: Whether ``symm_prec`` neglected a coupling the default threshold would have kept.
    neglected_couplings: bool
    #: ``R``: the impurity rotation the solver works in, in the fitting basis (columns: solver
    #: orbitals in the fitting orbitals).  RSPt's basis -> solver basis is ``rotation @ solver_rotation``.
    solver_rotation: np.ndarray | None = None
    #: Impurity orbitals of each block of the solver Hamiltonian, in the solver basis.
    solver_blocks: list | None = None
    #: What :func:`rspt2spectra.ed_basis.choose_ed_basis` reported (empty for ``ed_basis fit``).
    ed_info: dict | None = None
    #: :func:`rspt2spectra.h0.bath_fit_fingerprint` of the fit's input: equal keys, identical fits.
    fit_key: str | None = None
    #: Whether the fit was taken from ``solver_wisdom`` rather than made by this call.
    reused: bool = False


def fit_h0(
    h_dft,
    hyb,
    n_baths,
    w,
    eim,
    options,
    *,
    u4,
    rot_to_spherical,
    label,
    filename,
    verbose,
    wisdom=None,
    extra_verbose=False,
    comm=None,
):
    """Fit the bath and assemble h0.

    Parameters
    ----------
    h_dft, hyb : np.ndarray
        Local Hamiltonian and real-frequency hybridization function (``hyb`` has the frequency
        first), in RSPt's correlated basis.
    n_baths : int
        Bath orbitals per hybridizing impurity orbital, on average.
    options : rspt2spectra.FitOptions
    u4, rot_to_spherical : np.ndarray
        The Coulomb tensor and the map to spherical harmonics, which steer the choice of fitting
        basis (``options.u_densify``).
    label, filename : str
        Cluster label and the archive a new fit is recorded in.
    wisdom : WisdomStore, optional
        The state kept between calls: the fit is reused from it when its input is identical, the
        warm start reads its energies, and a new fit is kept in it.  Without one every fit is cold.
    """
    rank = 0 if comm is None else comm.rank
    label = label.strip()
    if wisdom is None:
        wisdom = WisdomStore(None, comm)
    # Every rank fits in rank 0's window and rank 0's basis and partition.
    x_lim = on_root(comm, lambda: fit_window(w, hyb, not options.fit_unocc))
    fit_basis = prepare_hyb_fit(
        hyb,
        h_dft,
        tol=options.symm_prec,
        verbose=verbose,
        w=w,
        x_lim=x_lim,
        u4=u4,
        to_spherical=rot_to_spherical,
        max_u_densify=options.u_densify,
        comm=comm,
        u_budget=options.fit_u_budget,
    )
    block_structure = fit_basis.block_structure
    # Everything the stored fit depends on: the hybridization and basis, and nBaths, mesh, gamma, weight.
    fit_key = bath_fit_fingerprint(fit_basis, w, eim, n_baths, options)

    # RSPt calls run_impmod_cluster twice per CSC iteration (the DC search, then the self-energy);
    # each call runs this fit.  If the two did not use the same bath fit, the DC would have been
    # determined on a different model than the one it is applied to.  Every rank holds rank 0's
    # state, so every rank takes the same branch.
    stored_fit = wisdom.state.bath_fit(fit_key, block_structure)
    if rank == 0:
        if stored_fit is not None:
            print("Reading stored bath energies and hopping parameters")
            print(
                f"Bath fit REUSED for {label!r} from solver_wisdom (hybridization fingerprint matches): the DC "
                "search and the selfenergy solve share the identical bath model.",
                flush=True,
            )
        else:
            print(f"Bath fit computed for {label!r} (solver_wisdom holds no fit of this input).", flush=True)

    # Seed a new fit with the latest stored bath energies: frozen (hoppings re-solved only) or
    # warm-started (held unless a refinement or global search beats it by warm_tol).  Gated on the fit being new,
    # not on a flag only rank 0 knows, so every rank takes the same branch into the collective fit.
    previous_energies = None
    if (options.freeze_bath_energies or options.warm_start) and stored_fit is None:
        previous_energies = wisdom.state.bath_energies(block_structure, rank=rank)
        if rank == 0:
            mode = "freeze_bath_energies is set" if options.freeze_bath_energies else "Warm start"
            if previous_energies is None:
                print(f"{mode}: no usable previous bath fit is stored; doing a cold, full fit.", flush=True)
            elif options.freeze_bath_energies:
                print("Bath energies FROZEN at the previous fit; re-solving hoppings only.", flush=True)
            else:
                print(f"Bath fit warm-started from the previous fit (margin {options.warm_tol:g}).", flush=True)

    bath_fit = fit_bath(
        fit_basis,
        w,
        eim,
        n_baths,
        options,
        stored_fit=stored_fit,
        previous_energies=previous_energies,
        verbose=verbose,
        comm=comm,
    )
    if stored_fit is None:
        on_root(comm, lambda: archive.store_bath_fit(filename, label, fit_key, block_structure, bath_fit))
        wisdom.state.bath = BathRecord(
            key=fit_key,
            blocks=repr(block_structure),
            ebs_star=list(bath_fit.ebs_star),
            vs_star=list(bath_fit.vs_star),
            shifts=list(bath_fit.shifts),
        )
        wisdom.save()

    # rspt2spectra turns the flattened star fit into the requested geometry and assembles h0,
    # including the star reference that classifies bath states as valence/conduction.
    H, _H_star, impurity, valence, conduction, v, H_bath, H_imp = assemble_h0(
        bath_fit.ebs_star,
        bath_fit.vs_star,
        bath_fit.shifts,
        h_dft,
        fit_basis.H_local_Q,
        fit_basis.Q,
        block_structure,
        bath_geometry=options.bath_geometry,
        w=w,
        eim=eim,
        label=label,
        verbose=verbose,
        extra_verbose=extra_verbose,
        comm=comm,
    )
    if extra_verbose and rank == 0:
        figures = plot_hyb_fit(
            w,
            eim,
            fit_basis.phase_hyb,
            bath_fit.ebs_star,
            bath_fit.vs_star,
            bath_fit.shifts,
            fit_basis.H_local_Q,
            block_structure,
            options.bath_geometry,
        )
        for index, figure in enumerate(figures):
            figure.savefig(f"bath_state_resolved_hybridization_fit_block_{index}.png")
    solver_rotation, solver_blocks, ed_info = on_root(
        comm,
        lambda: _ed_basis(fit_basis, H_imp, v, H_bath, u4, rot_to_spherical, w, eim, x_lim, options, verbose),
    )
    return FittedH0(
        H_imp=H_imp,
        impurity_indices=impurity,
        valence_bath_indices=valence,
        conduction_bath_indices=conduction,
        v=v,
        H_bath=H_bath,
        H_solver=H,
        rotation=fit_basis.Q,
        block_structure=block_structure,
        neglected_couplings=fit_basis.neglected_couplings,
        solver_rotation=solver_rotation,
        solver_blocks=solver_blocks,
        ed_info=ed_info,
        fit_key=fit_key,
        reused=stored_fit is not None,
    )


def _ed_basis(fit_basis, H_imp, v, H_bath, u4, rot_to_spherical, w, eim, x_lim, options, verbose):
    """``(R, blocks, info)``: the solver basis in the fitting basis (``ed_basis``), rank 0's decision.

    ``ed_basis fit`` solves in the fitting basis (``R = I``, the fit's blocks).  ``separate`` hands
    the fitted model -- in the fitting basis, after the ``symm_prec`` projection -- to
    :func:`rspt2spectra.ed_basis.choose_ed_basis`, with the Coulomb budget counted against RSPt's
    native tensor.
    """
    Q = fit_basis.Q
    fit_blocks = [list(b) for b in fit_basis.block_structure.blocks]
    n = Q.shape[0]
    if options.ed_basis == "fit":
        return np.eye(n, dtype=complex), fit_blocks, {}
    info = {}
    H_imp_fit = project_to_blocks(rotate_matrix(H_imp, Q), fit_blocks)
    R, blocks = choose_ed_basis(
        H_imp_fit,
        v @ Q,
        H_bath,
        rotate_4index_U(u4, Q),
        to_spherical=np.conj(Q.T) @ rot_to_spherical,
        w=w,
        eim=eim,
        x_lim=x_lim,
        max_u_densify=options.u_densify,
        u_terms_reference=count_u_terms(u4),
        tol=options.symm_prec,
        info=info,
    )
    if verbose:
        print(
            "ed_basis separate (default since Dec 2026): the fitting basis carries no Coulomb budget; the ED "
            "basis is chosen on the fitted model. 'ed_basis fit' on the solver line restores the single basis.",
            flush=True,
        )
        n_ref = max(info["u_terms_reference"], 1)
        if info["changed"]:
            print(
                f"ED basis: {info['shape']} (rotated away from the fitting basis); Coulomb terms "
                f"{info['u_terms_fit']} -> {info['u_terms']} (x{info['u_terms'] / n_ref:.2f} of RSPt's, "
                f"allowed x{options.u_densify:g}); solver blocks {info['sizes_fit']} -> {info['sizes']}.",
                flush=True,
            )
        else:
            print(
                f"ED basis: the fitting basis; Coulomb terms {info['u_terms']} "
                f"(x{info['u_terms'] / n_ref:.2f} of RSPt's, allowed x{options.u_densify:g}); "
                f"solver blocks {info['sizes']}.",
                flush=True,
            )
    if not info["changed"]:
        # The fitting basis stays: so do its blocks, exactly as with ``ed_basis fit``.
        return np.eye(n, dtype=complex), fit_blocks, info
    return R, [[int(i) for i in b] for b in blocks], info
