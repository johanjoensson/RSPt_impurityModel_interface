"""The wrapper's state between RSPt calls, kept in RSPt's ``solver_wisdom`` array.

``solver_wisdom`` is a per-cluster ``complex(8)`` array ``(msize, msize, nwisdom)`` that RSPt keeps in
memory between the double-counting and self-energy calls and saves in the ``sig`` file
(``green_selfenergy.F90``). State kept there follows ``sig``. Restart from an old ``sig`` and you get that
iteration's double counting and bath. Delete ``sig``, or set the RSPt debug keyword ``Nowisdom``, and the
next call starts cold. The HDF5 archive is only a record; nothing is read back from it.

What is kept (:class:`WisdomState`):

* the last bath fit, with the fingerprint of what it was fitted from. The self-energy call reuses the
  double-counting call's fit, and the next iteration warm-starts from its energies;
* the last double counting this interface returned, in RSPt's correlated basis. The next search is
  damped toward it;
* the charge sector and the determinant cap the double-counting search settled on, with the fit they were
  found on. The self-energy call of the same iteration (same fit) starts from them.

Layout. The last slice ``[:, :, -1]`` is RSPt's. With a solver double counting (``double_counting < 0``)
RSPt writes its FLL/AMF seed there before every double-counting call. On the next iteration it scales
that seed to the trace of what the slice then holds (``green_double_counting.F90``). The Hubbard I solver
leaves its double counting there. :meth:`WisdomStore.write_dc_seed` does the same with ours. Everything
else is a byte region. The record ends just before the last slice: a header (magic, version, length,
CRC-32) at the very end, the payload in front of it. RSPt places a shorter stored array at the *end* of a
longer one when it reads ``sig``, so a record anchored at the end survives a change of ``nwisdom``. A
missing, foreign or damaged record reads as an empty state.
"""

import struct
import zlib
from dataclasses import dataclass, field

import numpy as np
from rspt2spectra.utils import rotate_matrix

from .mpi import on_root

#: First field of the header: ``b"IMPMODWS"`` as a little-endian integer.
MAGIC = int.from_bytes(b"IMPMODWS", "little")
VERSION = 1
#: ``magic (u8), version (u4), payload length (u8), crc32 (u4)``, little-endian.
_HEADER = struct.Struct("<QIQI")

_KINDS = {"f": (0, np.dtype("<f8")), "c": (1, np.dtype("<c16")), "i": (2, np.dtype("<i8"))}
_DTYPES = dict(_KINDS.values())
_STRING = 3


@dataclass
class BathRecord:
    """A star bath fit, one entry per inequivalent block, and what it was fitted from."""

    #: :func:`rspt2spectra.h0.bath_fit_fingerprint` of the fit's input.
    key: str
    #: ``repr`` of the block structure the fit is partitioned by.
    blocks: str
    ebs_star: list
    vs_star: list
    shifts: list


@dataclass
class WisdomState:
    """Everything one call hands to the next.  ``None`` means nothing is known."""

    bath: BathRecord | None = None
    #: The double counting returned to RSPt (damped), in RSPt's correlated basis.
    dc: np.ndarray | None = None
    #: The charge sector and auto cap the double-counting search settled on.
    dc_sector: int | None = None
    dc_cap: int | None = None
    #: The bath fingerprint of the double-counting search that found ``dc_sector`` / ``dc_cap``.
    dc_fit_key: str | None = None
    #: What :func:`encode` could not fit last time (for the warning only; not stored).
    dropped: list = field(default_factory=list, compare=False)

    def bath_fit(self, key, block_structure):
        """``(ebs_star, vs_star, shifts)`` if the stored fit was made from exactly this input, else ``None``."""
        if self.bath is None or self.bath.key != key or self.bath.blocks != repr(block_structure):
            return None
        return self.bath.ebs_star, self.bath.vs_star, self.bath.shifts

    def bath_energies(self, block_structure, *, rank=0):
        """The stored fit's bath energies per inequivalent block, for the warm start and the freeze.

        Ignores the fingerprint: it wants the last energies the fitter produced, whatever they were
        fitted to.  ``None`` when nothing is stored, and also when the stored fit was made on another
        block partition (its per-block energies would seed the wrong blocks).
        """
        if self.bath is None:
            return None
        if self.bath.blocks != repr(block_structure):
            if rank == 0:
                print(
                    "The previous bath fit was made on another block partition; its bath energies are not reused.",
                    flush=True,
                )
            return None
        return [np.unique(np.asarray(eb, dtype=float)) for eb in self.bath.ebs_star]

    def previous_dc(self, corr_to_solver, *, rank=0):
        """The double counting last returned to RSPt, rotated into the solver basis ``corr_to_solver``.

        ``None`` when there is none, or when it was made for a cluster of another size.
        """
        if self.dc is None:
            return None
        corr_to_solver = np.asarray(corr_to_solver)
        if self.dc.shape != (corr_to_solver.shape[0],) * 2:
            if rank == 0:
                print(
                    f"The stored double counting has shape {self.dc.shape}, but this cluster has "
                    f"{corr_to_solver.shape[0]} orbitals; it is not damped against.",
                    flush=True,
                )
            return None
        return rotate_matrix(self.dc, corr_to_solver)

    def same_fit_as_dc(self, key):
        """Whether the double-counting search's sector and cap were found on the fit ``key``.

        ``key`` fingerprints the fit's *input*.  Only a kept fit guarantees the same *output*: a fit that
        did not fit into ``solver_wisdom`` is redone, and may land elsewhere.
        """
        return self.dc_fit_key is not None and self.dc_fit_key == key and self.bath is not None and self.bath.key == key


# --- the byte format -----------------------------------------------------------------------


def _record(name, value):
    """One ``(name, value)`` record: name, kind, shape, data."""
    name_bytes = name.encode("utf-8")
    if isinstance(value, str):
        data = value.encode("utf-8")
        code, shape = _STRING, (len(data),)
    else:
        array = np.asarray(value)
        try:
            code, dtype = _KINDS[array.dtype.kind]
        except KeyError:
            raise TypeError(f"cannot store {name!r} of dtype {array.dtype} in solver_wisdom") from None
        data = np.ascontiguousarray(array, dtype=dtype).tobytes()
        shape = array.shape
    return (
        struct.pack("<B", len(name_bytes))
        + name_bytes
        + struct.pack("<BB", code, len(shape))
        + struct.pack(f"<{len(shape)}Q", *shape)
        + data
    )


def _records(payload):
    """Parse :func:`_record` s back into ``{name: value}``."""
    out = {}
    pos = 0
    while pos < len(payload):
        (n_name,) = struct.unpack_from("<B", payload, pos)
        pos += 1
        name = payload[pos : pos + n_name].decode("utf-8")
        pos += n_name
        code, ndim = struct.unpack_from("<BB", payload, pos)
        pos += 2
        shape = struct.unpack_from(f"<{ndim}Q", payload, pos)
        pos += 8 * ndim
        if code == _STRING:
            out[name] = payload[pos : pos + shape[0]].decode("utf-8")
            pos += shape[0]
            continue
        dtype = _DTYPES[code]
        n_bytes = int(np.prod(shape, dtype=np.int64)) * dtype.itemsize
        out[name] = np.frombuffer(payload[pos : pos + n_bytes], dtype=dtype).reshape(shape).copy()
        pos += n_bytes
    if pos != len(payload):
        raise ValueError("solver_wisdom record overruns its payload")
    return out


def _groups(state):
    """The state as record groups, most important first: a group is stored whole or not at all."""
    groups = []
    if state.dc_fit_key is not None:
        search = {"dc/fit_key": state.dc_fit_key}
        if state.dc_sector is not None:
            search["dc/sector"] = np.int64(state.dc_sector)
        if state.dc_cap is not None:
            search["dc/cap"] = np.int64(state.dc_cap)
        groups.append(("double-counting sector and cap", search))
    if state.dc is not None:
        groups.append(("double counting", {"dc/rspt": np.asarray(state.dc, dtype=complex)}))
    if state.bath is not None:
        bath = {"fit/key": state.bath.key, "fit/blocks": state.bath.blocks}
        for i, (eb, vb, shift) in enumerate(zip(state.bath.ebs_star, state.bath.vs_star, state.bath.shifts)):
            bath[f"fit/ebs/{i}"] = np.asarray(eb, dtype=float)
            bath[f"fit/vs/{i}"] = np.asarray(vb, dtype=complex)
            bath[f"fit/shifts/{i}"] = np.asarray(shift)
        groups.append(("bath fit", bath))
    return groups


def encode(state, capacity):
    """``(bytes, dropped)``: the record (payload + header) for ``state``, at most ``capacity`` bytes.

    Groups that do not fit are left out whole, the last first (the bath fit, then the double counting).
    ``dropped`` names them.
    """
    groups = [
        (title, b"".join(_record(name, value) for name, value in records.items())) for title, records in _groups(state)
    ]
    dropped = []
    while groups and sum(len(data) for _, data in groups) + _HEADER.size > capacity:
        dropped.insert(0, groups.pop()[0])
    payload = b"".join(data for _, data in groups)
    if _HEADER.size > capacity:
        return b"", [title for title, _ in _groups(state)]
    header = _HEADER.pack(MAGIC, VERSION, len(payload), zlib.crc32(payload))
    return payload + header, dropped


def decode(region):
    """The :class:`WisdomState` in the byte ``region`` (record at its end), or ``None``."""
    region = bytes(region)
    if len(region) < _HEADER.size:
        return None
    magic, version, length, crc = _HEADER.unpack_from(region, len(region) - _HEADER.size)
    if magic != MAGIC or version != VERSION or length > len(region) - _HEADER.size:
        return None
    payload = region[len(region) - _HEADER.size - length : len(region) - _HEADER.size]
    if zlib.crc32(payload) != crc:
        return None
    try:
        records = _records(payload)
    except (ValueError, KeyError, struct.error, UnicodeDecodeError):
        return None
    state = WisdomState()
    if "dc/fit_key" in records:
        state.dc_fit_key = records["dc/fit_key"]
        state.dc_sector = int(records["dc/sector"]) if "dc/sector" in records else None
        state.dc_cap = int(records["dc/cap"]) if "dc/cap" in records else None
    if "dc/rspt" in records:
        state.dc = records["dc/rspt"]
    if "fit/key" in records:
        n_blocks = sum(1 for name in records if name.startswith("fit/ebs/"))
        state.bath = BathRecord(
            key=records["fit/key"],
            blocks=records["fit/blocks"],
            ebs_star=[records[f"fit/ebs/{i}"] for i in range(n_blocks)],
            vs_star=[records[f"fit/vs/{i}"] for i in range(n_blocks)],
            shifts=[records[f"fit/shifts/{i}"] for i in range(n_blocks)],
        )
    return state


def region_bytes(wisdom):
    """The bytes of every slice but the last, as a writable ``uint8`` view of ``wisdom`` (``None``: no room)."""
    if wisdom is None or wisdom.ndim != 3 or wisdom.shape[2] < 2 or wisdom.dtype != np.complex128:
        return None
    if not wisdom.flags.f_contiguous:
        raise ValueError("solver_wisdom must be RSPt's Fortran-ordered array")
    # A leading slab of the last axis of a Fortran-ordered array is contiguous: this is a view.
    return wisdom[:, :, :-1].reshape(-1, order="F").view(np.uint8)


# --- the store -----------------------------------------------------------------------------


#: RSPt reads the last slice as its "old format" (one number at [n, n]) when this holds.
def _looks_like_rspt_old_format(matrix):
    n = matrix.shape[0]
    return n >= 2 and abs(matrix[n - 2, n - 2]) * 1e6 + 1e-6 < abs(matrix[n - 1, n - 1])


class WisdomStore:
    """Rank 0's :class:`WisdomState`, read from RSPt's ``solver_wisdom`` view and written back to it.

    ``wisdom`` is the view (``None`` when RSPt sent none, or in a test without one: the state then starts
    empty and :meth:`save` keeps it in memory only).  Construction and :meth:`save` are collective: every
    rank holds and writes rank 0's state, so each rank's copy of the array is the same when RSPt's next
    call reads it.
    """

    def __init__(self, wisdom, comm=None):
        self._wisdom = wisdom
        self._comm = comm
        region = region_bytes(wisdom)
        self._capacity = 0 if region is None else region.size
        state = on_root(comm, lambda: None if region is None else decode(region))
        self.state = WisdomState() if state is None else state

    @property
    def rank(self):
        return 0 if self._comm is None else self._comm.rank

    @property
    def capacity(self):
        """Bytes available for the record (``0``: no ``solver_wisdom``, or only RSPt's slice)."""
        return self._capacity

    def save(self):
        """Write the state into ``solver_wisdom``; warn about what does not fit.  Collective."""
        if self._wisdom is None:
            return
        record, dropped = on_root(self._comm, lambda: encode(self.state, self._capacity))
        region = region_bytes(self._wisdom)
        if region is not None:
            region[:] = 0
            if record:
                region[region.size - len(record) :] = np.frombuffer(record, dtype=np.uint8)
        if dropped and self.rank == 0 and dropped != self.state.dropped:
            print(
                f"WARNING: solver_wisdom has room for {self._capacity} bytes; not kept for the next call: "
                f"{', '.join(dropped)}. The next call starts without it"
                + (
                    ": the self-energy call refits the bath, and its model can differ from the one the "
                    "double counting was found on"
                    if "bath fit" in dropped
                    else ""
                )
                + ". RSPt sizes the array by the Matsubara tail (nmats_tail); a longer tail makes room.",
                flush=True,
            )
        self.state.dropped = dropped

    def write_dc_seed(self, dc):
        """Leave ``dc`` (RSPt's basis, what ``sig_dc`` holds) in RSPt's last slice, as Hubbard I does.

        On the next iteration RSPt scales its FLL/AMF seed so that ``Tr(rho seed)`` equals
        ``Tr(rho dc)``, so the guess this interface receives starts near its own previous answer.
        Skipped (RSPt's seed stays) where RSPt would read the matrix as its old one-number format.
        """
        if self._wisdom is None or self._wisdom.ndim != 3:
            return
        n = dc.shape[0]
        if self._wisdom.shape[0] < n or self._wisdom.shape[1] < n:
            return
        if _looks_like_rspt_old_format(dc):
            if self.rank == 0:
                print(
                    "The double counting is not left in solver_wisdom's last slice: RSPt would read it as "
                    "its old one-number format. RSPt's next seed is its own FLL/AMF value, unscaled.",
                    flush=True,
                )
            return
        self._wisdom[:n, :n, -1] = dc


__all__ = ["BathRecord", "WisdomState", "WisdomStore", "decode", "encode", "region_bytes"]
