"""Build the genotype matrix and strict homozygous masks (RNA counts + pre-called panels)."""

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .formats import Counts, Panel, integers, normalize_assembly, save_npz


def read_manifest(path):
    with open(path, encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if not {"id", "counts"}.issubset(reader.fieldnames or []):
            raise ValueError("reference manifest needs tab-separated id and counts columns")
        rows = list(reader)
    ids = [row["id"] for row in rows]
    if not ids or not all(ids) or len(set(ids)) != len(ids):
        raise ValueError("reference IDs must be nonempty and unique")
    for row in rows:
        if not row["counts"]:
            raise ValueError(f"missing counts path for reference {row['id']}")
        if row.get("ref_ok", "1") not in {"0", "1"}:
            raise ValueError(f"ref_ok must be 0 or 1 for reference {row['id']}")
    return rows


def build_reference(panel_path, manifest, output, assembly="GRCh37"):
    asm = normalize_assembly(assembly)
    with np.load(panel_path, allow_pickle=False) as archive:
        panel = Panel.from_archive(archive, assembly=asm)
    rows = read_manifest(manifest)
    G = np.full((len(rows), len(panel.key)), -1, np.int8)
    stray = np.zeros(len(panel.key), np.int32)
    strict = {}
    for i, row in enumerate(rows):
        path = Path(manifest).parent / row["counts"]
        with np.load(path, allow_pickle=False) as z:
            is_precalled = "g" in z.files and "r" not in z.files
            if is_precalled:
                panel.check_id(z)
                if "idx" in z.files:
                    idx = integers(z["idx"], "idx")
                    panel.check_indices(idx)
                    g_vec = integers(z["g"], "g").astype(np.int8)
                    if idx.shape != g_vec.shape or np.any((g_vec < -1) | (g_vec > 2)):
                        raise ValueError(f"{path}: invalid sparse genotype calls")
                    G[i, idx] = g_vec
                else:
                    g_full = integers(z["g"], "g").astype(np.int8)
                    if len(g_full) != len(panel.key) or np.any((g_full < -1) | (g_full > 2)):
                        raise ValueError(f"{path}: full genotype vector must match panel length with -1..2")
                    G[i] = g_full
                if "strict_idx" in z.files and "strict_g" in z.files:
                    s_idx = integers(z["strict_idx"], "strict_idx")
                    s_g = integers(z["strict_g"], "strict_g").astype(np.int8)
                    panel.check_indices(s_idx)
                    strict[row["id"]] = (s_idx, s_g)
                else:
                    hom = np.flatnonzero((G[i] == 0) | (G[i] == 2))
                    strict[row["id"]] = (hom.astype(np.int32), G[i, hom].astype(np.int8))
                continue

        counts = Counts.read(path, panel)
        idx, r, a = counts.idx, counts.r, counts.a
        # 15_hs_score.py refs, PREREG_ROUND3 sections 5 and 7.
        d = r + a
        ok = d >= 8
        g = np.full(len(idx), -1, np.int8)
        g[ok & (a <= np.maximum(1, 0.05 * d))] = 0
        g[ok & (r <= np.maximum(1, 0.05 * d))] = 2
        het = ok & (a >= 2) & (r >= 2) & (a / np.maximum(d, 1) >= 0.15) & (a / np.maximum(d, 1) <= 0.85)
        g[het & (g == -1)] = 1
        G[i, idx] = g

        # 01_refmask.py, PREREG_ROUND4_MIXTURE section 2, main panel.
        mn = np.minimum(r, a)
        st = (d >= 10) & (mn >= 3) & (mn / np.maximum(d, 1) >= 0.03) & (mn / np.maximum(d, 1) < 0.15)
        stray[idx[st]] += 1
        hr = (d >= 10) & (a <= d // 100)
        ha = (d >= 10) & (r <= d // 100)
        m = hr | ha
        strict[row["id"]] = (idx[m], np.where(ha[m], 2, 0).astype(np.int8))

    masks = {}
    for ref, (idx, genotypes) in strict.items():
        keep = stray[idx] < 2
        order = np.argsort(idx[keep])
        masks[f"idx|{ref}"] = idx[keep][order].astype(np.int32)
        masks[f"g|{ref}"] = genotypes[keep][order]
    ids = [row["id"] for row in rows]
    extra = {"key_grch38": panel.key_grch38} if panel.key_grch38 is not None else {}
    save_npz(output, key=panel.key, af=panel.af, panel_id=panel.identifier, G=G, ids=ids,
             names=[row.get("name") or row["id"] for row in rows],
             groups=[row.get("group") or row["id"] for row in rows],
             ref_ok=np.array([int(row.get("ref_ok", 1)) for row in rows], dtype=np.uint8),
             **extra, **masks)


@dataclass
class Reference:
    panel: Panel
    G: np.ndarray
    ids: list[str]
    names: dict[str, str]
    groups: dict[str, str]
    usable: set[str]

    @classmethod
    def read(cls, path, assembly="GRCh37"):
        with np.load(path, allow_pickle=False) as z:
            panel = Panel.from_archive(z, assembly=assembly)
            ids = z["ids"].astype(str)
            names = z["names"].astype(str) if "names" in z.files else ids
            groups = z["groups"].astype(str) if "groups" in z.files else ids
            ok = z["ref_ok"] if "ref_ok" in z.files else np.ones(len(ids), bool)
            G = z["G"]
        if ids.ndim != 1 or not len(ids) or "" in ids or len(set(ids)) != len(ids):
            raise ValueError("ids must be a vector of unique, nonempty reference IDs")
        if any(x.shape != ids.shape for x in (names, groups, ok)) or not np.isin(ok, [0, 1]).all():
            raise ValueError("names, groups and binary ref_ok must have one entry per reference")
        if G.shape != (len(ids), len(panel.key)) or G.dtype.kind not in "iu" or G.min() < -1 or G.max() > 2:
            raise ValueError("G must be an integer matrix of references × panel sites with calls -1/0/1/2")
        return cls(panel, G, ids.tolist(), dict(zip(ids, names)), dict(zip(ids, groups)), set(ids[ok == 1]))


def read_mask(path, claim, panel_path=None, assembly="GRCh37"):
    """Read just one mask, including original refmask_main.npz with a separate panel."""
    with np.load(path, allow_pickle=False) as z:
        if panel_path is not None:
            with np.load(panel_path, allow_pickle=False) as p:
                panel = Panel.from_archive(p, assembly=assembly)
            panel.check_id(z)
            if "key" in z.files and Panel.from_archive(z).identifier != panel.identifier:
                raise ValueError("mask and supplied panel have different coordinates or frequencies")
        elif {"key", "af"}.issubset(z.files):
            panel = Panel.from_archive(z, assembly=assembly)
        else:
            raise ValueError("this mask needs --panel with the original panel_sites.npz")
        if f"idx|{claim}" not in z.files or f"g|{claim}" not in z.files:
            raise ValueError(f"no strict homozygous mask for reference {claim!r}")
        idx = integers(z[f"idx|{claim}"], "mask idx")
        g = integers(z[f"g|{claim}"], "mask genotype")
    if idx.shape != g.shape or not np.all((g == 0) | (g == 2)):
        raise ValueError("a strict mask needs one homozygous genotype (0 or 2) per index")
    panel.check_indices(idx)
    return panel, (idx, g.astype(np.int8))
