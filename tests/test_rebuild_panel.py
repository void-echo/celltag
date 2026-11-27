import csv
import hashlib
import io
import json
import tarfile

import numpy as np
import pytest

from celltag import rebuild
from celltag.cli import main
from celltag.formats import Panel


@pytest.fixture
def inputs(tmp_path):
    bundle = tmp_path / "public"
    bundle.mkdir()
    key = (1 << 29) + np.arange(11, 19)
    panel = Panel(key, np.full(8, 0.25), key + 10)
    np.savez(bundle / "panel_sites_v2.npz", key=panel.key, af=panel.af, key_grch38=panel.key_grch38)
    np.savez(bundle / "array_probe_map.npz", panel_id=panel.identifier,
             probe_id=[100, 200, 300, 400, 500], idx=[0, 1, 2, 3, 4], b_is_alt=[1, 0, 1, 1, 1])
    metadata = bundle / "cellosaurus_mapping.tsv"
    metadata.write_text(
        "entry_id\tcellosaurus_id\tname\tdonor_group\tref_ok\tarray_mask\tread_genotypes\t"
        "benchmark_id\tbenchmark_name\tbenchmark_group\n"
        "CVCL_1192_ARRAY\tCVCL_1192\tEFO-27\tCVCL_1192\t1\t1\t1\t"
        "character(0)\tcharacter(0)\tcharacter(0)\n"
        "CVCL_1192\tCVCL_1192\tEFO-27\tCVCL_1192\t1\t1\t1\tCVCL_1192\tEFO-27\tCVCL_1192\n"
        "B\tB\tLine B\tB\t1\t0\t0\tB\tLine B\tB\n"
        "C\tC\tLine C\tC\t0\t0\t1\tC\tLine C\tC\n"
    )
    (bundle / "birdseed_samples.tsv").write_text(
        "sample\tentry_id\nEFO\tCVCL_1192_ARRAY\nB1\tB\nB2\tB\nC1\tC\n"
    )
    profiles = {
        "idx|0": [0, 2, 5], "g|0": [2, 0, 0],
        "strict_idx|0": [0, 5], "strict_g|0": [2, 0],
        "idx|1": [1, 7], "g|1": [1, 2], "strict_idx|1": [7], "strict_g|1": [2],
        "idx|2": [5, 6], "g|2": [2, 0], "strict_idx|2": [5, 6], "strict_g|2": [2, 0],
    }
    np.savez(bundle / "public_read_profiles.npz", panel_id=panel.identifier,
             entry_id=["CVCL_1192_ARRAY", "CVCL_1192", "B"], stray_idx=[5], **profiles)
    archive = tmp_path / "birdseed.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        for name, payload in {
            "EFO": b"SNP_A-100\t0\t0.1\nSNP_A-200\t0\t0.01\nSNP_A-300\t1\t0.10001\n"
                   b"SNP_A-400\t-1\t0.01\nSNP_A-500\t1\t0.01\n",
            "B2": b"SNP_A-100\t2\t0.01\nSNP_A-200\t0\t0.01\n",
            "B1": b"SNP_A-100\t0\t0.01\nSNP_A-200\t-1\t0.01\nOTHER-1\t0\t0\n",
            "C1": b"SNP_A-100\t0\t0.01\n",
            "unlisted": b"unrecognized payload",
        }.items():
            data = b"header\ncolumn names\n" + payload
            member = tarfile.TarInfo(f"birdseed/{name}.birdseed.data.txt")
            member.size = len(data)
            tar.addfile(member, io.BytesIO(data))
    payload = archive.read_bytes()
    (bundle / "birdseed.json").write_text(json.dumps({
        "url": "https://example.invalid/birdseed.tar.gz",
        "sha256": hashlib.sha256(payload).hexdigest(), "bytes": len(payload),
    }))
    return bundle, archive, tmp_path / "rebuilt.npz"


def run_rebuild(inputs, *extra, local=True):
    bundle, archive, output = inputs
    args = ["rebuild-panel", "--public-bundle", str(bundle), "-o", str(output)]
    if local:
        args += ["--birdseed-tar", str(archive)]
    return main([*args, *extra])


def test_rebuild_merges_array_and_read_profiles(inputs):
    assert run_rebuild(inputs, "--threads", "2") == 0
    with np.load(inputs[2], allow_pickle=False) as z:
        assert z["ids"].tolist() == ["CVCL_1192_ARRAY", "CVCL_1192", "B"]
        assert z["groups"].tolist() == ["CVCL_1192", "CVCL_1192", "B"]
        assert z["names"].tolist() == ["EFO-27", "EFO-27", "Line B"]
        assert z["G"].dtype == np.int8
        np.testing.assert_array_equal(z["G"], [
            [-1, 2, 0, -1, 1, 0, -1, -1],
            [-1, 1, -1, -1, -1, -1, -1, 2],
            [-1, 2, -1, -1, -1, -1, -1, -1],
        ])
        assert z["key_grch38"].tolist() == (z["key"] + 10).tolist()
        assert z["idx|CVCL_1192_ARRAY"].tolist() == [1]
        assert z["g|CVCL_1192_ARRAY"].tolist() == [2]
        assert z["idx|B"].tolist() == [6]
        assert z["g|B"].tolist() == [0]


def test_preserve_benchmark_inactive_rows_and_names(inputs, monkeypatch):
    bundle, archive, output = inputs
    payload = archive.read_bytes()
    downloaded = []

    def urlopen(url, timeout):
        assert url == "https://example.invalid/birdseed.tar.gz"
        downloaded.append(url)
        return io.BytesIO(payload)

    monkeypatch.setattr(rebuild, "urlopen", urlopen)
    assert run_rebuild(inputs, "--preserve-benchmark-groups", local=False) == 0
    assert len(downloaded) == 1
    with np.load(output, allow_pickle=False) as z:
        assert z["ids"].tolist() == ["character(0)", "CVCL_1192", "B", "C"]
        assert z["groups"][0] == z["names"][0] == "character(0)"
        assert z["ref_ok"].tolist() == [1, 1, 1, 0]
        assert z["idx|C"].tolist() == [0]
        assert z["g|C"].tolist() == [0]


def test_benchmark_only_array_is_used_only_in_benchmark_mode(inputs):
    bundle, _, output = inputs
    (bundle / "birdseed_samples.tsv").write_text(
        "sample\tentry_id\tbenchmark_only\nEFO\tCVCL_1192_ARRAY\t0\n"
        "B1\tB\t0\nB2\tB\t1\nC1\tC\t0\n"
    )
    metadata = bundle / "cellosaurus_mapping.tsv"
    metadata.write_text(metadata.read_text().replace("B\tB\tLine B\tB\t1\t0\t0", "B\tB\tLine B\tB\t1\t1\t0"))

    assert run_rebuild(inputs) == 0
    with np.load(output, allow_pickle=False) as z:
        assert z["ids"].tolist() == ["CVCL_1192_ARRAY", "CVCL_1192", "B"]
        assert z["G"][2].tolist() == [0, -1, -1, -1, -1, -1, -1, -1]
        assert z["idx|B"].tolist() == [0, 6]
        assert z["g|B"].tolist() == [0, 0]

    assert run_rebuild(inputs, "--preserve-benchmark-groups") == 0
    with np.load(output, allow_pickle=False) as z:
        assert z["G"][2].tolist() == [-1, 2, -1, -1, -1, -1, -1, -1]
        assert z["idx|B"].tolist() == [1, 6]
        assert z["g|B"].tolist() == [2, 0]


def test_rebuild_rejects_checksum_mismatch_atomically(inputs, capsys):
    _, archive, output = inputs
    output.write_bytes(b"prior output")
    archive.write_bytes(b"x" * archive.stat().st_size)
    with pytest.raises(SystemExit) as error:
        run_rebuild(inputs)
    assert error.value.code == 1
    assert "SHA-256" in capsys.readouterr().err
    assert output.read_bytes() == b"prior output"


def test_rebuild_rejects_excluded_metadata_before_opening_archive(inputs, monkeypatch, capsys):
    bundle, _, output = inputs
    table = bundle / "cellosaurus_mapping.tsv"
    with table.open() as handle:
        assert len(list(csv.DictReader(handle, delimiter="\t"))) == 4
    table.write_text(table.read_text().replace("Line C", "CVCL_0030"))

    def unexpected_call(*args, **kwargs):
        pytest.fail("Birdseed parsing started before checking metadata")

    monkeypatch.setattr(rebuild, "verified_archive", unexpected_call)
    with pytest.raises(SystemExit):
        run_rebuild(inputs)
    assert "excluded reference" in capsys.readouterr().err
    assert not output.exists()
