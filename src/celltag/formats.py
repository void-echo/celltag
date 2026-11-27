"""Panel coordinates (GRCh37 and GRCh38), sparse counts and atomic output."""

import hashlib
import math
import os
from contextlib import contextmanager
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np


def integers(values, field):
    if values.ndim != 1 or values.dtype.kind not in "iu":
        raise ValueError(f"{field} must be a one-dimensional integer array")
    return values.astype(np.int64, copy=False)


def normalize_assembly(assembly):
    if assembly is None or str(assembly).strip() == "":
        return "GRCh37"
    token = str(assembly).strip().upper()
    if token in {"GRCH37", "HG19", "B37", "HS37D5"}:
        return "GRCh37"
    if token in {"GRCH38", "HG38"}:
        return "GRCh38"
    raise ValueError(f"unsupported assembly {assembly!r} (expected GRCh37 or GRCh38)")


@dataclass
class Panel:
    key: np.ndarray
    af: np.ndarray
    key_grch38: np.ndarray | None = None
    assembly: str = "GRCh37"

    @classmethod
    def from_archive(cls, archive, assembly="GRCh37"):
        asm = normalize_assembly(assembly)
        key = integers(archive["key"], "key")
        af = archive["af"].astype(np.float64)
        if not len(key) or np.any(key[1:] <= key[:-1]):
            raise ValueError("panel keys must be nonempty, unique and sorted")
        if np.any((key >> 29) < 1) or np.any((key & ((1 << 29) - 1)) == 0):
            raise ValueError("panel keys must encode positive chromosome codes and 1-based positions")
        if af.shape != key.shape or not np.all(np.isfinite(af) & (af >= 0) & (af <= 1)):
            raise ValueError("af must contain one ALT frequency in [0, 1] per panel site")
        k38 = None
        if "key_grch38" in archive.files:
            k38 = integers(archive["key_grch38"], "key_grch38")
            if k38.shape != key.shape:
                raise ValueError("key_grch38 must have the same length as key")
            pos38 = k38[k38 > 0]
            if len(pos38):
                if np.any((pos38 >> 29) < 1) or np.any((pos38 & ((1 << 29) - 1)) == 0):
                    raise ValueError("key_grch38 positive entries must encode chromosome codes and 1-based positions")
                if len(np.unique(pos38)) != len(pos38):
                    raise ValueError("key_grch38 positive entries must be unique")
        if asm == "GRCh38" and k38 is None:
            raise ValueError("panel archive does not contain GRCh38 coordinates (key_grch38)")
        return cls(key, af, k38, asm)

    @cached_property
    def identifier(self):
        digest = hashlib.sha256()
        for array, dtype in ((self.key, "<i8"), (self.af, "<f8")):
            digest.update(np.ascontiguousarray(array, dtype=dtype))
        return digest.hexdigest()

    def assembly_keys(self, assembly=None):
        """Return (sorted_coord_keys, canonical_panel_indices) for the chosen assembly."""
        asm = normalize_assembly(assembly or self.assembly)
        if asm == "GRCh37":
            return self.key, np.arange(len(self.key), dtype=np.int32)
        if self.key_grch38 is None:
            raise ValueError("panel archive does not contain GRCh38 coordinates (key_grch38)")
        valid = np.flatnonzero(self.key_grch38 > 0).astype(np.int32)
        if not len(valid):
            raise ValueError("panel archive has zero mapped GRCh38 coordinates")
        k38 = self.key_grch38[valid]
        order = np.argsort(k38, kind="stable")
        return k38[order], valid[order]

    @cached_property
    def blocks(self):
        # fmix.py, PREREG_ROUND4_MIXTURE section 2: 10 Mb genomic blocks.
        active = self.key
        if self.assembly == "GRCh38" and self.key_grch38 is not None:
            active = np.where(self.key_grch38 > 0, self.key_grch38, self.key)
        CHR = (active >> 29).astype(np.int64)
        POS = (active & ((1 << 29) - 1)).astype(np.int64)
        BLOCK_BP = 10_000_000
        return np.unique(CHR * 1000 + POS // BLOCK_BP, return_inverse=True)[1].astype(np.int32)

    def check_id(self, archive):
        if "panel_id" in archive and str(archive["panel_id"].item()) != self.identifier:
            raise ValueError("panel mismatch: the site coordinates or ALT frequencies differ")

    def check_indices(self, idx):
        if np.any(idx < 0) or np.any(idx >= len(self.key)):
            raise ValueError("site index outside the supplied panel")
        if np.any(idx[1:] <= idx[:-1]) and len(np.unique(idx)) != len(idx):
            raise ValueError("duplicate site index")


@dataclass
class Counts:
    idx: np.ndarray
    r: np.ndarray
    a: np.ndarray
    sample_id: str
    mouse_fraction: float | None = None
    species_flag: str = "not_screened"
    n_human_markers: int | None = None
    n_mouse_markers: int | None = None
    assembly: str | None = None

    @classmethod
    def read(cls, path, panel):
        with np.load(path, allow_pickle=False) as archive:
            panel.check_id(archive)
            idx, r, a = (integers(archive[k], k) for k in ("idx", "r", "a"))
            sample = str(archive["sample_id"].item()) if "sample_id" in archive else Path(path).stem
            mf = None
            if "mouse_fraction" in archive.files:
                val = float(archive["mouse_fraction"].item())
                mf = None if math.isnan(val) or val < 0 else val
            sflag = str(archive["species_flag"].item()) if "species_flag" in archive.files else "not_screened"
            nh = int(archive["n_human_markers"].item()) if "n_human_markers" in archive.files else None
            nm = int(archive["n_mouse_markers"].item()) if "n_mouse_markers" in archive.files else None
            asm = str(archive["assembly"].item()) if "assembly" in archive.files else None
        if idx.shape != r.shape or idx.shape != a.shape or np.any(r < 0) or np.any(a < 0):
            raise ValueError(f"{path}: idx, r, a must have equal lengths and nonnegative counts")
        panel.check_indices(idx)
        return cls(idx, r, a, sample, mf, sflag, nh, nm, asm)


@contextmanager
def atomic_output(path, mode="wb"):
    path = Path(path)
    encoding = None if "b" in mode else "utf-8"
    with NamedTemporaryFile(mode=mode, encoding=encoding, dir=path.parent, prefix=f".{path.name}.", delete=False) as tmp:
        try:
            yield tmp
            tmp.close()
            os.replace(tmp.name, path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)


def save_npz(path, **arrays):
    with atomic_output(path) as handle:
        np.savez_compressed(handle, **arrays)
