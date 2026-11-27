"""Numerical regressions against the actual archived scripts and public read counts."""

import csv
import importlib.util
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from celltag import fmix, score
from celltag.formats import Counts
from celltag.reference import Reference, read_mask

FIXTURES = Path(__file__).with_name("fixtures")


def import_original(path):
    spec = importlib.util.spec_from_file_location("archived_" + path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def archived(tmp_path, monkeypatch):
    # Both scripts open project data at import. Supply their original on-disk layout in the test directory.
    work = tmp_path / "round3/work"
    site_dir = tmp_path / "ref/human_cs"
    masks = tmp_path / "round4/work"
    for path in (work, site_dir, masks):
        path.mkdir(parents=True)
    monkeypatch.setenv("N13_BASE", str(tmp_path))
    monkeypatch.setenv("N13_PI", "0")
    monkeypatch.setenv("N13_MASKTAG", "")
    monkeypatch.setattr(sys, "argv", ["archive", "import_only"])
    monkeypatch.setattr(sys, "dont_write_bytecode", True)

    # The published KRAS table contains observed base counts. The AF and comparator
    # genotypes here are test inputs shared by both scorers, not population estimates.
    key = (12 << 29) + np.array([25398284, 25398285])
    af = np.array([0.19, 0.72], np.float32)
    G = np.array([[0, 2], [2, 1], [1, -1]], np.int8)
    ids = ["A", "B", "C"]
    np.savez(site_dir / "panel_sites.npz", key=key, af=af)
    np.save(work / "hsref_G.npy", G)
    (work / "hs_refset.tsv").write_text("ref_cvcl\nA\nB\nC\n")
    strict = {"idx|A": np.arange(2, dtype=np.int32), "g|A": G[0]}
    np.savez(masks / "refmask_main.npz", **strict)
    ref_path = tmp_path / "reference.npz"
    np.savez(ref_path, G=G, key=key, af=af, ids=ids, **strict)

    with (FIXTURES / "read_counts.tsv").open() as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    paths = []
    for acc in sorted({row["acc"] for row in rows}):
        run = [row for row in rows if row["acc"] == acc]
        idx = np.array([int(row["pos"]) - 25398284 for row in run], np.int32)
        # 82_kras_g12.sh: GRCh37 forward-strand reference is C at both positions.
        r = np.array([int(row["C"]) for row in run], np.uint16)
        a = np.array([sum(int(row[base]) for base in "AGT") for row in run], np.uint16)
        np.testing.assert_array_equal(r + a, [int(row["depth"]) for row in run])
        path = tmp_path / f"{acc}.npz"
        np.savez(path, idx=idx, r=r, a=a)
        paths.append(path)
    return ref_path, paths


def test_uncapped_site_ll_matches_archived_kernel(archived):
    original = import_original(FIXTURES / "score_baseline.py")
    r = np.arange(11)
    for depth in range(11):
        rr = r[r <= depth]
        aa = depth - rr
        np.testing.assert_array_equal(score.site_ll(rr, aa), original.site_ll(rr, aa))


def test_fractional_cap_preserves_depth_and_read_ratio(archived):
    ref_path, paths = archived
    original = import_original(FIXTURES / "score_baseline.py")
    ref = Reference.read(ref_path)
    for path in paths:
        counts = Counts.read(path, ref.panel)
        ll = score.site_ll(counts.r, counts.a)
        # An independent continuous-binomial calculation with the common
        # generalized binomial coefficient omitted from all three states.
        scale = 10 / np.maximum(counts.r + counts.a, 10)
        r, a = counts.r * scale, counts.a * scale
        kernel = lambda p: p ** a * (1 - p) ** r
        expected = np.log([kernel(.01), .6 * kernel(.5) + .2 * (kernel(.1) + kernel(.9)), kernel(.99)])
        np.testing.assert_allclose(ll, expected, atol=1e-13)
        llr, n, cov = score.score_one(counts, ref)
        old_llr, old_n, old_cov = original.score_one(path)
        np.testing.assert_array_equal(n, old_n)
        assert cov == old_cov
        if np.any(r != np.round(r)) or np.any(a != np.round(a)):
            assert np.any(llr != old_llr)



def test_f_thinning_fit_and_interval_match_original(archived):
    ref_path, paths = archived
    original = import_original(FIXTURES / "mixture_baseline.py")
    panel, mask = read_mask(ref_path, "A")
    path = next(path for path in paths if path.stem == "DRR400547")  # both sites exceed the depth cap
    counts = Counts.read(path, panel)
    args = (counts.idx, counts.r, counts.a)
    seed = f"{counts.sample_id}|A"
    table = fmix.site_table(*args, mask, seed, panel.af, panel.blocks)
    expected = original.site_table(*args, "A", seed)
    for field in expected:
        np.testing.assert_array_equal(table[field], expected[field])
    result, rounded = fmix.fit(table, seed), original.fit(expected, seed)
    for name in ["n_sites", "depth_sum", "foreign_sum", "n_blocks", "f_hat", "f_lo", "f_hi", "e_hat", "pi_hat"]:
        assert result[name] == rounded[name]
    for name in ["lrt0", "lrt1"]:
        assert result[name] == pytest.approx(rounded[name], abs=1e-5)


def test_exact_frequencies_preserve_borderline_grid_change():
    # Audit example: all 1,000 sites are just below the next frequency bin.
    table = dict(n=np.full(1000, 2), k=np.repeat([0, 1, 2], [953, 38, 9]),
                 pf=np.full(1000, .0549), block=np.arange(1000) // 50)
    exact = fmix.fit(table, "boundary", nboot=30)
    rounded = fmix.fit({**table, "pf": np.round(table["pf"], 2)}, "boundary", nboot=30)
    assert exact["f_hat"] == pytest.approx(.50)
    assert rounded["f_hat"] == pytest.approx(.53)
    assert abs(exact["f_lo"] - rounded["f_lo"]) <= .06
    assert abs(exact["f_hi"] - rounded["f_hi"]) <= .06


def test_real_calibration_scores_match_original_decisions(tmp_path, monkeypatch):
    work = tmp_path / "round3/work"
    work.mkdir(parents=True)
    for name in ("hs_thresholds.tsv", "hsref_groups.tsv"):
        shutil.copyfile(FIXTURES / name, work / name)
    monkeypatch.setenv("N13_BASE", str(tmp_path))
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    original = import_original(FIXTURES / "decision_baseline.py")
    meta = SimpleNamespace(usable=original.USABLE, names=original.NM, groups=original.GOF)

    row = pd.read_csv(FIXTURES / "calibration.tsv", sep="\t").iloc[0]
    triples = [(row.true_ref, row.llr_true, row.n_true), (row.loo_best, row.llr_loo, row.n_loo)]
    triples.extend((row[f"swap{i}"], row[f"llr_swap{i}"], row[f"n_swap{i}"]) for i in range(3))
    scores = {ref: {"llr": llr, "n_sites": n} for ref, llr, n in triples}
    wide = {"acc": row.acc, "n_cov": max(n for _, _, n in triples)}
    for ref, llr, n in triples:
        wide[f"llr|{ref}"], wide[f"n|{ref}"] = llr, n
    (work / f"{row.acc}.stats").write_text("status=ok\n")
    for claim in (row.true_ref, row.swap0):
        runs = pd.DataFrame([{"acc": row.acc, "bp": "calib", "claim": claim}])
        expected = original.call_runs(runs, pd.DataFrame([wide]), [work], {}).iloc[0]
        actual = score.call_scores(scores, meta, claim)
        for field in ("call", "call_ps", "n_claimed", "llr_claimed", "llr_claimed_per_site",
                      "best", "llr_best", "best_other", "llr_best_other", "best_is_claimed_group"):
            assert actual[field] == expected[field]
        assert actual.get("identity_ref", "") == expected.identity_ref
