"""The wrapper's state in RSPt's ``solver_wisdom``: format, layout rules, and what RSPt does to the array.

The layout rules come from RSPt itself (``green_selfenergy.F90``, ``green_double_counting.F90``):
the last slice is RSPt's; a stored array shorter than the current one is read into its *end*; the
array is zero when nothing was stored, when it was dropped, or with the debug keyword ``Nowisdom``.
"""

import numpy as np
import pytest

pytest.importorskip("mpi4py")
from mpi4py import MPI

from impurityModel_interface.wisdom import (
    BathRecord,
    WisdomState,
    WisdomStore,
    decode,
    encode,
    region_bytes,
)

N = 10


def _array(nwisdom, n=N):
    return np.zeros((n, n, nwisdom), dtype=complex, order="F")


def _state(n_bath=8, n_block=5):
    rng = np.random.default_rng(7)
    return WisdomState(
        bath=BathRecord(
            key="f" * 64,
            blocks="BlockStructure(blocks=[[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]])",
            ebs_star=[np.sort(rng.normal(size=n_bath))],
            vs_star=[rng.normal(size=(n_bath, 1, n_block)) + 1j * rng.normal(size=(n_bath, 1, n_block))],
            shifts=[rng.normal(size=(n_block, n_block))],
        ),
        dc=rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N)),
        dc_sector=9,
        dc_cap=1234,
        dc_fit_key="f" * 64,
    )


def _assert_same(a, b):
    assert (a.dc_sector, a.dc_cap, a.dc_fit_key) == (b.dc_sector, b.dc_cap, b.dc_fit_key)
    np.testing.assert_array_equal(a.dc, b.dc)
    assert (a.bath.key, a.bath.blocks) == (b.bath.key, b.bath.blocks)
    for name in ("ebs_star", "vs_star", "shifts"):
        for x, y in zip(getattr(a.bath, name), getattr(b.bath, name)):
            np.testing.assert_array_equal(x, y)
            assert x.dtype == y.dtype


@pytest.mark.parametrize("nwisdom", [4, 16])
def test_round_trip_through_rspt_array(nwisdom):
    wisdom = _array(nwisdom)
    store = WisdomStore(wisdom)
    store.state = _state()
    store.save()

    _assert_same(WisdomStore(wisdom).state, _state())


def test_the_last_slice_is_never_written():
    wisdom = _array(6)
    wisdom[:, :, -1] = 3.5 - 1.25j  # RSPt's double-counting seed
    seed = wisdom[:, :, -1].copy()
    store = WisdomStore(wisdom)
    store.state = _state()
    store.save()
    np.testing.assert_array_equal(wisdom[:, :, -1], seed)


def test_the_region_is_a_view_of_rspt_memory():
    wisdom = _array(3)
    region = region_bytes(wisdom)
    region[0] = 1
    assert wisdom[0, 0, 0] != 0
    assert region.size == N * N * 2 * 16


def test_survives_rspt_placing_it_at_the_end_of_a_longer_array():
    """``selfenergy_read``: ``solver_wisdom(:,:,nwisdom-nwisdom0+1:) = stored``."""
    short = _array(6)
    store = WisdomStore(short)
    store.state = _state()
    store.save()

    longer = _array(10)
    longer[:, :, 10 - 6 :] = short
    _assert_same(WisdomStore(longer).state, _state())


@pytest.mark.parametrize("nwisdom", [1, 2])
def test_too_small_drops_whole_groups_last_first(nwisdom, capsys):
    wisdom = _array(nwisdom)
    store = WisdomStore(wisdom)
    store.state = _state()
    store.save()
    out = capsys.readouterr().out
    back = WisdomStore(wisdom).state
    if nwisdom == 1:
        # Only RSPt's slice: nothing is kept.
        assert store.capacity == 0
        assert back == WisdomState()
        return
    # 1600 bytes: the sector and cap fit; the 10x10 DC (1600 bytes alone) and the bath fit do not.
    assert "not kept for the next call: double counting, bath fit" in out
    assert back.bath is None and back.dc is None
    assert (back.dc_sector, back.dc_cap) == (9, 1234)


def test_the_bath_fit_is_dropped_before_the_double_counting(capsys):
    wisdom = _array(3)  # 3200 bytes: the DC fits, the bath fit after it does not
    store = WisdomStore(wisdom)
    store.state = _state(n_bath=20)
    store.save()
    assert "not kept for the next call: bath fit" in capsys.readouterr().out
    back = WisdomStore(wisdom).state
    assert back.bath is None
    np.testing.assert_array_equal(back.dc, _state(n_bath=20).dc)


def test_a_group_is_kept_whole_or_not_at_all():
    state = _state()
    record, dropped = encode(state, 400)
    assert dropped == ["double counting", "bath fit"]
    back = decode(np.frombuffer(record, dtype=np.uint8))
    assert back.dc is None and back.bath is None and back.dc_sector == 9


def test_an_empty_array_is_an_empty_state():
    assert WisdomStore(_array(6)).state == WisdomState()


def test_a_damaged_record_is_an_empty_state():
    wisdom = _array(6)
    store = WisdomStore(wisdom)
    store.state = _state()
    store.save()
    region = region_bytes(wisdom)
    region[region.size - 200] ^= 0xFF  # inside the payload: the CRC no longer matches
    assert WisdomStore(wisdom).state == WisdomState()


def test_another_solvers_wisdom_is_an_empty_state():
    """RSPt's own ED packs ``[n_blocks, -nreim, nsingles..., energies..., V...]`` from the front."""
    wisdom = _array(6)
    wisdom[0, 0, 0] = 2 - 1j
    wisdom[1:4, 0, 0] = [0.3, -0.2, 0.1]
    assert WisdomStore(wisdom).state == WisdomState()
    # And the Hubbard I seed in the last slice alone.
    wisdom = _array(6)
    wisdom[:, :, -1] = np.eye(N)
    assert WisdomStore(wisdom).state == WisdomState()


def test_without_an_array_the_state_lives_in_memory_only():
    store = WisdomStore(None)
    assert store.state == WisdomState() and store.capacity == 0
    store.state.dc_sector = 3
    store.save()  # nothing to write into: no error


def test_the_dc_is_left_in_rspts_last_slice():
    wisdom = _array(4)
    dc = np.diag(np.linspace(20, 21, N)).astype(complex)
    WisdomStore(wisdom).write_dc_seed(dc)
    np.testing.assert_array_equal(wisdom[:, :, -1], dc)
    # Our region is untouched by it.
    assert not np.any(wisdom[:, :, :-1])


def test_a_dc_rspt_would_read_as_its_old_format_is_not_left(capsys):
    """``green_double_counting.F90:408``: ``|W(n-1,n-1)|*1e6 + 1e-6 < |W(n,n)|`` means one number."""
    wisdom = _array(4)
    wisdom[:, :, -1] = 7.0  # RSPt's seed
    dc = np.diag([20.0] * (N - 2) + [0.0, 20.0]).astype(complex)
    WisdomStore(wisdom).write_dc_seed(dc)
    np.testing.assert_array_equal(wisdom[:, :, -1], 7.0)
    assert "old one-number format" in capsys.readouterr().out


def test_every_rank_holds_and_writes_rank_zeros_state():
    """Each rank keeps its own copy of the array between RSPt's calls; they must agree."""
    comm = MPI.COMM_WORLD
    wisdom = _array(6)
    if comm.rank == 0:
        seeded = WisdomStore(None)
        seeded.state = _state()
        record, _ = encode(seeded.state, region_bytes(wisdom).size)
        region_bytes(wisdom)[-len(record) :] = np.frombuffer(record, dtype=np.uint8)
    store = WisdomStore(wisdom, comm)  # other ranks' arrays are empty: they get rank 0's state
    _assert_same(store.state, _state())
    store.state.dc_sector = 11 + comm.rank  # a rank-dependent value must not leak into the array
    store.save()
    gathered = comm.allgather(wisdom.copy())
    for other in gathered:
        np.testing.assert_array_equal(other, gathered[0])
    assert WisdomStore(wisdom).state.dc_sector == 11
