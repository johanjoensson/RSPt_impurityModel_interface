"""The record the wrapper writes to ``impurityModel_data.h5`` -- the only module that imports h5py.

The file holds one group ``"<label> <iteration>"`` per DMFT iteration.  The solver problem in it
(options, meshes, blocks, ``H solver``) is written by ``impurityModel.api.write_selfenergy_group``;
what is the wrapper's own is the iteration counter, each new bath fit, the damped double counting,
the sector and cap the DC search settled on, and the results handed back to RSPt.

The file is a record, never read back: what one call hands to the next lives in RSPt's
``solver_wisdom`` (:mod:`impurityModel_interface.wisdom`) and travels with the ``sig`` file.  Writes
happen on rank 0 only.
"""

from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as package_version

import h5py as h5
import numpy as np
from impurityModel.api import write_selfenergy_group

FILENAME = "impurityModel_data.h5"


def write_dataset(group, name, data):
    """Create dataset ``name`` in ``group``, replacing an existing one.

    Re-entering a partly written iteration group (after a crash-restart, or because the DC and
    self-energy passes share one group) must not fail on "name already exists".
    """
    if name in group:
        del group[name]
    group.create_dataset(name, data=data)


def _group_name(label, iteration):
    return f"{label.strip()} {iteration}"


def _last_iteration(f):
    return int(f.attrs.get("last iteration", 1))


def _iteration_group(f, label):
    """This iteration's group, created if the self-energy pass has not written it yet."""
    name = _group_name(label, _last_iteration(f))
    return f[name] if name in f else f.create_group(name)


# --- bath fit ------------------------------------------------------------------------------


def store_bath_fit(filename, label, fingerprint, block_structure, fit):
    """Store a freshly made fit under a new iteration.  Rank 0 only.

    A fit that was not reused starts the next iteration: the counter advances past every group the
    cluster already has.
    """
    with h5.File(filename, "a") as ar:
        if "last iteration" not in ar.attrs:
            ar.attrs["last iteration"] = 1
        iteration = ar.attrs["last iteration"]
        while _group_name(label, iteration) in ar:
            iteration += 1
        ar.attrs["last iteration"] = iteration
        fit_g = ar.require_group(f"{label} {iteration}/Bath fit")
        fit_g.attrs["hyb fingerprint"] = fingerprint
        fit_g.attrs["block structure"] = repr(block_structure)
        if fit.warm_start_info is not None:
            # Audit trail, one entry per inequivalent block: whether the previous energies were held,
            # refined in place or replaced by the global fit ("cold" when there was nothing to start
            # from), and the costs the decision compared (NaN when not computed; "cost warm" is the
            # cost of a frozen fit).
            fit_g.attrs["warm start"] = [info["status"] for info in fit.warm_start_info]
            for key in ("cost held", "cost refined", "cost warm", "cost global"):
                fit_g.attrs[key] = np.array([info.get(key, np.nan) for info in fit.warm_start_info], dtype=float)
        for key, values in (("vs_star", fit.vs_star), ("ebs_star", fit.ebs_star), ("shifts", fit.shifts)):
            group = fit_g.require_group(key)
            for index, value in zip(block_structure.inequivalent_blocks, values):
                write_dataset(group, f"{index}", value)


# --- the solver problem --------------------------------------------------------------------


def write_problem(
    filename,
    label,
    *,
    line,
    solver_line,
    tau,
    delta,
    w,
    iw,
    h_solver,
    h_dft,
    h_bath,
    v,
    u4,
    dc,
    corr_to_solver,
    rot_to_spherical,
    layout,
    operators=None,
    shell_ls=None,
    fit_rotation=None,
    ed_rotation=None,
):
    """Write the solver problem of this iteration into its group.  Rank 0 only.

    ``line`` is the parsed :class:`~impurityModel_interface.solver_line.SolverLine` (with the
    temperature on its basis options), ``layout`` the ``(impurity, valence, conduction)`` orbital
    indices, ``operators`` the model's :class:`LocalOperators` (solver basis) or ``None``.  Next to
    the solver's own record this stamps the fit options, the bath size, the ``corr_to_solver``
    rotation (so the archive is self-contained) and the versions that made it.
    ``corr_to_solver = fit_rotation @ ed_rotation``: RSPt's basis -> fitting basis -> ED basis; the
    two factors are stored too when given.
    """
    impurity, valence, conduction = layout
    with h5.File(filename, "a") as f:
        if "last iteration" not in f.attrs:
            f.attrs["last iteration"] = 1
        group = _iteration_group(f, label)
        write_selfenergy_group(
            group,
            basis=line.basis,
            solver=line.solver,
            delta=delta,
            w=w,
            iw=iw,
            h_solver=h_solver,
            u4=u4,
            dc=dc,
            rot_to_spherical=rot_to_spherical,
            impurity_orbitals=impurity,
            valence_orbitals=valence,
            conduction_orbitals=conduction,
            h_dft=h_dft,
            h_bath=h_bath,
            v=v,
            operators=operators,
        )
        # The basis holds the occupation the solve actually used (the double-counting sector, not N0).
        per_shell = [line.basis.nominal_occ[a] for a in sorted(line.basis.nominal_occ)]
        if len(per_shell) > 1:
            group.attrs["nominal occupation"] = sum(per_shell)
            write_dataset(group, "nominal occupation per shell", np.asarray(per_shell, dtype=int))
        if shell_ls:
            write_dataset(group, "Spherical shell l", np.asarray(shell_ls, dtype=int))
        group.attrs["n_baths"] = line.n_baths
        for key, value in line.fit.to_attrs().items():
            group.attrs[key] = value
        group.attrs["solver line"] = solver_line.strip()
        for package in ("impurityModel", "rspt2spectra", "impurityModel_interface"):
            try:
                group.attrs[f"{package} version"] = package_version(package)
            except PackageNotFoundError:
                pass
        write_dataset(group, "corr_to_solver", corr_to_solver)
        if fit_rotation is not None:
            write_dataset(group, "fit_rotation", fit_rotation)
        if ed_rotation is not None:
            write_dataset(group, "ed_rotation", ed_rotation)


def write_selfenergy(filename, label, results, sig_static, sig_real, sig, rotate_green, u):
    """Store the self-energy pass's results (already in RSPt's basis where RSPt receives them).

    ``rotate_green(G, u)`` rotates the solver's Green's functions back to the correlated basis.
    Rank 0 only.
    """
    with h5.File(filename, "a") as f:
        group = f[_group_name(label, f.attrs["last iteration"])]
        write_dataset(group, "thermal_rho", results["thermal_rho"])
        write_dataset(group, "rhos", results["rhos"])
        write_dataset(group, "Sigma Static", sig_static)
        write_dataset(group, "Sigma real", sig_real)
        write_dataset(group, "Sigma Matsubara", sig)
        if results["gs_matsubara"] is not None:
            write_dataset(group, "Gimp Matsubara", rotate_green(results["gs_matsubara"], u))
        if results["gs_realaxis"] is not None:
            write_dataset(group, "Gimp real", rotate_green(results["gs_realaxis"], u))


# --- double counting -----------------------------------------------------------------------


def write_double_counting(filename, label, *, alpha, guess_fingerprint, converged, damped, sector, cap):
    """Record the double counting of this iteration.  Rank 0 only.

    The full damped matrix is stored (never the bare mu) and fingerprinted against the guess it was
    computed from, so the archive can be audited for whether the next iteration's incoming DC is a
    continuation of this answer.  ``converged`` is what the criterion says, before damping; the two
    coincide on the first iteration.
    """
    with h5.File(filename, "a") as f:
        group = _iteration_group(f, label)
        group.attrs["DC damping alpha"] = alpha
        group.attrs["DC guess fingerprint"] = guess_fingerprint
        write_dataset(group, "DC converged", converged)
        write_dataset(group, "DC damped", damped)
        if sector is not None:
            group.attrs["DC ground state sector"] = int(sector)
        if cap is not None:
            group.attrs["DC ground state cap"] = int(cap)


def record_dc_audit_attr(filename, label, comm, attr, value):
    """Stamp one audit attribute on this iteration's group (``"DC search unreachable"`` / ``"failed"``).

    Lets a charge-self-consistent run be audited for which iterations determined a double counting
    and which fell back to the previous value.  Writes on rank 0; nothing reads it back, so there is
    no broadcast.  A failed stamp is reported and swallowed: this runs in a failure handler, and an
    exception on rank 0 alone would leave the other ranks waiting at the next barrier.
    """
    if comm is not None and comm.rank != 0:
        return
    try:
        with h5.File(filename, "a") as f:
            _iteration_group(f, label).attrs[attr] = value
    except Exception as error:
        print(f"Could not record {attr!r} in {filename}: {error!r}", flush=True)
