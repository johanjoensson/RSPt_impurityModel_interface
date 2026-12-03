"""The double-counting damping anchor must be *our* previous answer.

RSPt does not carry impurityModel's double counting between CSC iterations. It zeroes ``sig_dc`` at
the top of every ``double_counting`` call (``green_double_counting.F90:73``) and refills it with its
own FLL/AMF potential, scaled to the trace of the last slice of ``solver_wisdom``. Damping toward the
incoming ``sig_dc`` therefore returned a double counting that does not satisfy the criterion the
search just converged.

The anchor is the answer kept in ``solver_wisdom`` by :class:`WisdomStore`, in RSPt's basis, and
rotated into the current solver basis when read. The sector and cap the search settled on are handed
to the self-energy call of the same fit.
"""

import numpy as np
import pytest

from impurityModel_interface.solve import split_total_over_groups as _split_total_over_groups
from impurityModel_interface.wisdom import BathRecord, WisdomState


def _unitary(n, seed=1):
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n)))
    return q


def test_returns_none_without_a_previous_answer():
    """First call of a fresh run: nothing to damp against, so the caller returns the
    converged value undamped rather than mixing it with RSPt's unrelated guess."""
    assert WisdomState().previous_dc(np.eye(2)) is None


def test_the_previous_answer_is_rotated_into_the_current_solver_basis():
    """Kept in RSPt's basis, read in whatever solver basis this iteration's fit chose."""
    dc_solver_prev = np.diag([24.1, 23.7, 22.0]).astype(complex)
    c_prev, c_now = _unitary(3, 1), _unitary(3, 2)
    state = WisdomState(dc=c_prev @ dc_solver_prev @ c_prev.conj().T)

    expected = c_now.conj().T @ c_prev @ dc_solver_prev @ c_prev.conj().T @ c_now
    np.testing.assert_allclose(state.previous_dc(c_now), expected, atol=1e-12)
    # The same basis gives the same matrix back.
    np.testing.assert_allclose(state.previous_dc(c_prev), dc_solver_prev, atol=1e-12)


def test_a_previous_answer_of_another_size_is_not_used(capsys):
    state = WisdomState(dc=np.eye(4, dtype=complex))
    assert state.previous_dc(np.eye(2)) is None
    assert "not damped against" in capsys.readouterr().out


def test_damping_formula_reproduces_the_criterion_on_the_first_iteration():
    """The property the whole change exists for: with no previous answer, what RSPt receives
    is exactly what the criterion converged to."""
    dc_converged = np.diag([25.3, 25.3]).astype(complex)
    previous = WisdomState().previous_dc(np.eye(2))

    damped = dc_converged if previous is None else previous + 0.5 * (dc_converged - previous)

    np.testing.assert_allclose(damped, dc_converged)


def test_the_sector_and_cap_belong_to_the_fit_they_were_found_on():
    """The self-energy call uses the DC call's sector and cap only on the same bath fit: the one
    that follows it in the same iteration, not a later iteration's."""
    fit_a = BathRecord(key="fit A", blocks="b", ebs_star=[], vs_star=[], shifts=[])
    state = WisdomState(bath=fit_a, dc_sector=9, dc_cap=222, dc_fit_key="fit A")
    assert state.same_fit_as_dc("fit A")
    assert not state.same_fit_as_dc("fit B")
    assert not WisdomState().same_fit_as_dc("fit A")


def test_a_refit_does_not_inherit_the_sector_and_cap():
    """The key fingerprints the fit's input; only a kept fit is the same model.  When the fit did not
    fit into solver_wisdom the self-energy call refits, and the search's sector need not apply."""
    assert not WisdomState(dc_sector=9, dc_cap=222, dc_fit_key="fit A").same_fit_as_dc("fit A")


@pytest.mark.parametrize(
    "total, nominal, expected_total",
    [
        (9, {0: 8}, 9),
        (7, {0: 8}, 7),
        (9, {0: 4, 1: 4}, 9),
        (6, {0: 4, 1: 4}, 6),
        (0, {0: 2, 1: 2}, 0),
    ],
)
def test_the_sector_split_preserves_the_total(total, nominal, expected_total):
    """Whatever the group layout, the seed must carry the sector the DC search found."""
    occ = _split_total_over_groups(total, nominal)
    assert sum(occ.values()) == expected_total
    assert set(occ) == set(nominal)
    assert all(v >= 0 for v in occ.values()), occ


def test_the_sector_split_keeps_the_incoming_shape():
    """Only the difference moves: a split impurity stays near the filling RSPt asked for."""
    occ = _split_total_over_groups(9, {0: 4, 1: 4})
    assert sum(occ.values()) == 9
    # One group takes the extra electron; neither is re-derived from scratch.
    assert sorted(occ.values()) == [4, 5]
