import json

import numpy as np
import pytest

from celltag.cli import main


def run_cli(*args):
    return main([str(x) for x in args])


def write_counts(path, r, a, idx=None, **metadata):
    idx = np.arange(len(r)) if idx is None else idx
    np.savez(path, idx=idx, r=np.asarray(r, np.uint16), a=np.asarray(a, np.uint16), **metadata)
    return path


@pytest.fixture(scope="module")
def lines(tmp_path_factory):
    base = tmp_path_factory.mktemp("cell_lines")
    rng = np.random.default_rng(717)
    n = 3200
    i = np.arange(n)
    # Two chromosomes, each spanning sixteen 10 Mb blocks. Both donors are drawn under HWE.
    key = ((1 + i // 1600) << 29) | (1 + i % 1600 * 100_000)
    panel = base / "panel.npz"
    np.savez(panel, key=key, af=np.full(n, 0.5, np.float32))
    genotypes = rng.binomial(2, 0.5, (2, n))
    for name, g in zip(("A", "B"), genotypes):
        write_counts(base / f"reference-{name}.npz", 40 - g * 20, g * 20)
    manifest = base / "refs.tsv"
    manifest.write_text("id\tcounts\tname\nA\treference-A.npz\tLine A\nB\treference-B.npz\tLine B\n")
    reference = base / "reference.npz"
    assert run_cli("build-ref", "--panel", panel, "--manifest", manifest, "-o", reference) == 0
    with np.load(reference) as z:
        np.testing.assert_array_equal(z["G"], genotypes)

    # Independent test libraries, including allelic imbalance at heterozygous sites.
    het_share = rng.choice([0.1, 0.5, 0.9], genotypes.shape, p=[0.2, 0.6, 0.2])
    p = np.where(genotypes == 1, het_share, genotypes / 2)
    p = 0.001 + p * 0.998
    for name, alt_share in zip(("A", "B"), p):
        a = rng.binomial(40, alt_share)
        write_counts(base / f"sample-{name}.npz", 40 - a, a)

    # Choose the source of each read first, then draw its allele from that donor.
    n_b = rng.binomial(40, 0.30, n)
    assert 0.295 < n_b.sum() / (n * 40) < 0.305
    a = rng.binomial(40 - n_b, p[0]) + rng.binomial(n_b, p[1])
    write_counts(base / "mixture.npz", 40 - a, a, sample_id="mixed-run")
    return base, reference


@pytest.mark.parametrize(("sample", "call", "winner"), [("A", "consistent", "A"), ("B", "rejected", "B")])
def test_claim_and_best_reference(lines, capsys, sample, call, winner):
    base, reference = lines
    run_cli("score", "--counts", base / f"sample-{sample}.npz", "--reference", reference, "--claim", "A")
    row = json.loads(capsys.readouterr().out)
    assert row["call"] == row["call_ps"] == call
    assert row["best_ref"] == winner
    assert row["scores"]["A"] == {"n_sites": 3200, "llr": row["llr_claimed"]}
    assert row["scores"]["B"]["n_sites"] == 3200
    if call == "rejected":
        assert row["identity_ref"] == row["best_other_ref"] == "B"


def test_thirty_percent_mixture(lines, tmp_path):
    base, reference = lines
    out = tmp_path / "f.json"
    run_cli("f", "--counts", base / "mixture.npz", "--mask", reference, "--claim", "A", "-o", out)
    row = json.loads(out.read_text())
    assert 0.2 < row["f_hat"] < 0.4
    assert 0.025 <= row["f_lo"] <= row["f_hat"] <= row["f_hi"] < 0.9
    assert row["sample_id"] == "mixed-run" and row["n_blocks"] == 32
    assert row["judge_f"] and row["det"] and not row["f_mis"]
    assert row["f_class"] == "mixture"


@pytest.mark.parametrize(("n", "expected"), [(499, "undeterminable"), (500, "consistent")])
def test_score_coverage_gate(lines, tmp_path, capsys, n, expected):
    base, reference = lines
    with np.load(base / "sample-A.npz") as z:
        path = write_counts(tmp_path / "short.npz", z["r"][:n], z["a"][:n])
    run_cli("score", "--counts", path, "--ref", reference, "--claim", "A")
    row = json.loads(capsys.readouterr().out)
    assert row["call"] == row["call_ps"] == expected
    assert row["n_claimed"] == n
    assert row["best_ref"] == (None if n == 499 else "A")


@pytest.mark.parametrize(("n", "expected"), [(0, "undeterminable"), (999, "undeterminable"), (1000, "none")])
def test_f_coverage_gate_and_standalone_archive_mask(lines, tmp_path, capsys, n, expected):
    base, reference = lines
    with np.load(reference) as z:
        idx, g = z["idx|A"][:n], z["g|A"][:n]
    path = write_counts(tmp_path / "strict.npz", np.where(g == 0, 10, 0), np.where(g == 2, 10, 0), idx)
    mask = tmp_path / "refmask_main.npz"
    np.savez(mask, **{"idx|A": idx, "g|A": g})
    run_cli("f", "--counts", path, "--mask", mask, "--panel", base / "panel.npz", "--claim", "A")
    row = json.loads(capsys.readouterr().out)
    assert row["n_sites"] == n and row["f_class"] == expected
    if n == 0:
        assert row["f_hat"] is row["f_lo"] is row["f_hi"] is None


def test_reference_calls_and_noisy_sites(tmp_path):
    idx = np.arange(10)
    r = np.array([7, 8, 9, 99, 13, 10, 0, 89, 0, 85])
    a = np.array([0, 0, 1, 1, 7, 0, 12, 11, 10, 15])
    write_counts(tmp_path / "A.npz", r[::-1], a[::-1], idx[::-1])
    write_counts(tmp_path / "B.npz", [97, 97], [3, 3], np.array([5, 6]))
    write_counts(tmp_path / "C.npz", [97, 85], [3, 15], np.array([5, 6]))
    manifest = tmp_path / "refs.tsv"
    manifest.write_text("id\tcounts\nA\tA.npz\nB\tB.npz\nC\tC.npz\n")
    panel, out = tmp_path / "panel.npz", tmp_path / "ref.npz"
    np.savez(panel, key=(1 << 29) + idx + 1, af=np.full(10, 0.25))
    run_cli("build-ref", "--panel", panel, "--manifest", manifest, "-o", out)
    with np.load(out) as z:
        np.testing.assert_array_equal(z["G"][0], [-1, 0, 0, 0, 1, 0, 2, -1, 2, 1])
        np.testing.assert_array_equal(z["idx|A"], [3, 6, 8])
        np.testing.assert_array_equal(z["g|A"], [0, 2, 2])


def test_reject_counts_from_another_panel(lines, tmp_path, capsys):
    _, reference = lines
    path = write_counts(tmp_path / "wrong.npz", [1], [0], panel_id="different")
    with pytest.raises(SystemExit):
        run_cli("score", "--counts", path, "--ref", reference, "--claim", "A")
    assert "panel mismatch" in capsys.readouterr().err
