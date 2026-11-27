"""Tests for celltag v2: GRCh37/GRCh38 dual assembly, low_het_archive_flag, and mouse species guard."""

import json

import numpy as np
import pytest

from celltag.cli import main
from celltag.count import match_fasta_chromosomes, pack_ad, write_targets
from celltag.formats import Panel
from celltag.qc import (
    DEFAULT_MARKERS,
    KMER_K,
    assess_het_qc,
    canonical_kmers_from_seq,
    classify_species,
    load_species_markers,
    screen_fastq_files,
)


def run_cli(*args):
    return main([str(x) for x in args])


def test_dual_assembly_panel_pack_ad_and_inversion(tmp_path):
    # Sites 0, 1, 2 sorted on GRCh37, with a micro-inversion between sites 1 and 2 on GRCh38.
    k37 = np.array([(1 << 29) | 1000, (1 << 29) | 2000, (1 << 29) | 3000], dtype=np.int64)
    k38 = np.array([(1 << 29) | 1050, (1 << 29) | 3100, (1 << 29) | 2050], dtype=np.int64)
    af = np.array([0.30, 0.45, 0.60], dtype=np.float32)
    panel_path = tmp_path / "dual_panel.npz"
    np.savez(panel_path, key=k37, key_grch38=k38, af=af, chr_names=np.array(["1"]), chr_codes=np.array([1]))

    with np.load(panel_path) as z:
        p37 = Panel.from_archive(z, assembly="GRCh37")
        p38 = Panel.from_archive(z, assembly="GRCh38")
    assert p37.identifier == p38.identifier

    # Chromosome auto-matching supports chr1 on hg38 FASTAs even when panel lists "1"
    cmap38 = match_fasta_chromosomes({"1": 1}, ["chr1", "chr2"])
    assert cmap38 == {"chr1": 1}

    targets38 = write_targets(tmp_path / "t38.tsv", p38, cmap38, assembly="GRCh38")
    assert targets38.read_text().splitlines() == ["chr1\t1050", "chr1\t2050", "chr1\t3100"]

    # Pileup on GRCh38 coordinates maps back to canonical GRCh37 indices [0, 1, 2] in ascending order
    ad_lines = [b"chr1\t1050\t12,0\n", b"chr1\t2050\t0,15\n", b"chr1\t3100\t7,8\n"]
    packed = pack_ad(ad_lines, p38, cmap38, "hg38_run", assembly="GRCh38")
    np.testing.assert_array_equal(packed["idx"], [0, 1, 2])
    np.testing.assert_array_equal(packed["r"], [12, 7, 0])
    np.testing.assert_array_equal(packed["a"], [0, 8, 15])


def test_low_het_archive_guard_separates_f003_artifact_from_haploid_and_diploid():
    n = 600
    idx = np.arange(n, dtype=np.int32)
    af = np.full(n, 0.40, dtype=np.float64)

    # 1. F003-like reference-allele capture bias: 96.5% 0/0, 1.5% het, 0.5% 1/1
    r_art = np.full(n, 8, dtype=np.int32)
    a_art = np.zeros(n, dtype=np.int32)
    r_art[:9], a_art[:9] = 4, 4       # 1.5% apparent het
    r_art[9:12], a_art[9:12] = 0, 8   # 0.5% apparent hom-alt
    qc_art = assess_het_qc(idx, r_art, a_art, af)
    assert qc_art["low_het_archive_flag"] is True
    assert qc_art["het_qc_status"] == "low_het_reference_bias_artifact"

    # 2. Genuine near-haploid human line (like CH-157MN / HAP1): 0.5% het, but 35% 1/1 hom-alt!
    r_hap = np.where(idx < 210, 0, 10)
    a_hap = np.where(idx < 210, 10, 0)
    r_hap[:3], a_hap[:3] = 5, 5
    qc_hap = assess_het_qc(idx, r_hap, a_hap, af)
    assert qc_hap["low_het_archive_flag"] is False
    assert qc_hap["het_qc_status"] == "near_haploid_or_extreme_loh"

    # 3. Normal diploid cell line: ~18% het, ~20% hom-alt
    r_dip = np.full(n, 10, dtype=np.int32)
    a_dip = np.zeros(n, dtype=np.int32)
    r_dip[:110], a_dip[:110] = 5, 5
    r_dip[110:230], a_dip[110:230] = 0, 10
    qc_dip = assess_het_qc(idx, r_dip, a_dip, af)
    assert qc_dip["low_het_archive_flag"] is False
    assert qc_dip["het_qc_status"] == "ok"


def test_species_kmer_screen_and_cli_propagation(tmp_path, capsys):
    rng = np.random.default_rng(20261125)
    bases = np.array(list("ACGT"))
    hs_seq = "".join(rng.choice(bases, 4000)).encode("ascii")
    mm_seq = "".join(rng.choice(bases, 4000)).encode("ascii")
    hk = np.unique(canonical_kmers_from_seq(hs_seq, k=KMER_K))
    mk = np.unique(canonical_kmers_from_seq(mm_seq, k=KMER_K))
    hk_only = np.setdiff1d(hk, mk)
    mk_only = np.setdiff1d(mk, hk)
    markers_npz = tmp_path / "markers.npz"
    np.savez(markers_npz, human_kmers=hk_only, mouse_kmers=mk_only, k=np.int32(KMER_K))

    # Write pure mouse FASTQ and 10% mouse mixture FASTQ
    def make_fq(path, n_hs, n_mm):
        lines = []
        for i in range(n_hs):
            start = (i * 37) % (len(hs_seq) - 80)
            read = hs_seq[start:start + 75].decode()
            lines.append(f"@hs_{i}\n{read}\n+\n{'I' * 75}\n")
        for i in range(n_mm):
            start = (i * 41) % (len(mm_seq) - 80)
            read = mm_seq[start:start + 75].decode()
            lines.append(f"@mm_{i}\n{read}\n+\n{'I' * 75}\n")
        path.write_text("".join(lines))
        return path

    fq_mouse = make_fq(tmp_path / "mouse.fq", 2, 198)
    fq_mix = make_fq(tmp_path / "mix.fq", 180, 20)
    fq_human = make_fq(tmp_path / "human.fq", 199, 1)

    markers = (hk_only, mk_only, KMER_K)
    r_mouse = screen_fastq_files([fq_mouse], markers)
    r_mix = screen_fastq_files([fq_mix], markers)
    r_human = screen_fastq_files([fq_human], markers)
    assert r_mouse["species_flag"] == "mouse" and r_mouse["mouse_fraction"] > 0.95
    assert r_mix["species_flag"] == "human_mouse_mixture" and 0.05 <= r_mix["mouse_fraction"] < 0.50
    assert r_human["species_flag"] == "human" and r_human["mouse_fraction"] < 0.02

    # Verify CLI `celltag species --fastq`
    assert run_cli("species", "--fastq", fq_mouse, "--markers", markers_npz) == 0
    sp_out = json.loads(capsys.readouterr().out)
    assert sp_out["species_flag"] == "mouse"

    # Verify build-ref with pre-called genotype row + dual-assembly score & f propagation
    n_sites = 1200
    k37 = ((1 << 29) | (1000 + np.arange(n_sites) * 50000)).astype(np.int64)
    k38 = ((1 << 29) | (2000 + np.arange(n_sites) * 50000)).astype(np.int64)
    af = np.full(n_sites, 0.4, dtype=np.float32)
    panel = tmp_path / "panel.npz"
    np.savez(panel, key=k37, key_grch38=k38, af=af)

    g_a = rng.choice([0, 1, 2], size=n_sites, p=[0.4, 0.2, 0.4]).astype(np.int8)
    np.savez(tmp_path / "pre_A.npz", g=g_a)
    manifest = tmp_path / "refs.tsv"
    manifest.write_text("id\tcounts\tname\nA\tpre_A.npz\tLineA\n")
    ref_npz = tmp_path / "ref.npz"
    assert run_cli("build-ref", "--panel", panel, "--manifest", manifest, "-o", ref_npz) == 0

    # Sample with embedded mouse_fraction and F003-like low-het counts
    counts_npz = tmp_path / "sample_art.npz"
    np.savez(counts_npz, idx=np.arange(n_sites, dtype=np.int32),
             r=np.full(n_sites, 8, dtype=np.uint16), a=np.zeros(n_sites, dtype=np.uint16),
             mouse_fraction=np.float64(0.992), species_flag="mouse", assembly="GRCh38")
    assert run_cli("score", "--counts", counts_npz, "--ref", ref_npz, "--claim", "A", "--assembly", "GRCh38", "--compact") == 0
    scored = json.loads(capsys.readouterr().out)
    assert scored["assembly"] == "GRCh38"
    assert scored["low_het_archive_flag"] is True
    assert scored["species_flag"] == "mouse" and scored["mouse_fraction"] == pytest.approx(0.992)
    assert "scores" not in scored


def test_classify_species_boundaries():
    assert classify_species(10, 10)["species_flag"] == "undeterminable"
    assert classify_species(960, 40)["species_flag"] == "human"
    assert classify_species(950, 50)["species_flag"] == "human_mouse_mixture"
    assert classify_species(500, 500)["species_flag"] == "mouse"


def test_packaged_default_species_markers():
    assert DEFAULT_MARKERS.is_file()
    hk, mk, k = load_species_markers()
    assert k == 25
    assert len(hk) == 50_000 and len(mk) == 50_000
    assert np.all(hk[:-1] < hk[1:]) and np.all(mk[:-1] < mk[1:])
    assert len(np.intersect1d(hk, mk)) == 0
