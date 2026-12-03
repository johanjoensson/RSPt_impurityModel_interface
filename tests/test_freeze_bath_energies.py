"""``freeze_bath_energies`` and the warm start: seed this fit with the previous fit's bath energies.

The interface side is :meth:`WisdomState.bath_energies`. It reads the bath energies of the fit kept in
``solver_wisdom`` and ignores the hybridization fingerprint, unlike the reuse path, because the point is
to hold them fixed across the fingerprint change a new DMFT iteration brings. This pins that lookup. The
fit itself is exercised in rspt2spectra's ``test_freeze_bath_energies_solves_only_hoppings``.
"""

from types import SimpleNamespace

import numpy as np
import pytest

h5 = pytest.importorskip("h5py")

from impurityModel_interface.archive import write_dataset as h5_write_dataset  # noqa: E402
from impurityModel_interface.wisdom import BathRecord, WisdomState  # noqa: E402

BLOCKS = SimpleNamespace(inequivalent_blocks=[0, 2])


def _state(eb0, eb2, blocks=BLOCKS):
    return WisdomState(
        bath=BathRecord(
            key="k",
            blocks=repr(blocks),
            ebs_star=[np.asarray(eb0, dtype=float), np.asarray(eb2, dtype=float)],
            vs_star=[np.zeros((len(eb0), 1, 1)), np.zeros((len(eb2), 1, 1))],
            shifts=[np.zeros((1, 1)), np.zeros((1, 1))],
        )
    )


def test_returns_none_when_no_fit_is_kept():
    assert WisdomState().bath_energies(BLOCKS) is None


def test_reads_the_kept_energies_and_dedupes():
    eb = _state([-0.51, -0.19, -0.19], [-0.61, -0.29]).bath_energies(BLOCKS)
    assert eb is not None
    np.testing.assert_allclose(eb[0], [-0.51, -0.19])  # duplicate collapsed, sorted
    np.testing.assert_allclose(eb[1], [-0.61, -0.29])


def test_a_fit_on_another_block_partition_is_not_reused(capsys):
    # The energies are kept per inequivalent block; on a changed partition they would seed the
    # wrong blocks, so the lookup gives nothing and the caller does a cold fit.
    state = _state([-0.5], [-0.8], blocks="BlockStructure(blocks=[[0, 1, 2]])")
    assert state.bath_energies(BLOCKS) is None
    assert "another block partition" in capsys.readouterr().out


def test_the_energies_ignore_the_fingerprint():
    # A new iteration brings a new hybridization: the reuse path refuses, the warm start does not.
    state = _state([-0.5], [-0.8])
    assert state.bath_fit("another fingerprint", BLOCKS) is None
    np.testing.assert_allclose(state.bath_energies(BLOCKS)[0], [-0.5])


def test_write_dataset_overwrites(tmp_path):
    with h5.File(tmp_path / "test.h5", "w") as f:
        g = f.create_group("g")
        h5_write_dataset(g, "data", np.arange(3))
        h5_write_dataset(g, "data", np.arange(5))  # must not raise, and must store the new data
        assert np.array_equal(g["data"][...], np.arange(5))
