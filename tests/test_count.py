import io
import json
import sys
from contextlib import contextmanager
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import pytest

from celltag import count as count_mod, rangeproxy, segments
from celltag.cli import main
from celltag.count import count_run, pack_ad, pipeline
from celltag.formats import Panel, save_npz


@pytest.mark.parametrize(("source", "required"), [
    (["--bam", "in.bam"], {"samtools", "bcftools"}),
    (["--fastq", "in.fq"], {"minimap2", "samtools", "bcftools"}),
    (["--sra", "SRR000001"], {"fastq-dump", "minimap2", "samtools", "bcftools"}),
])
def test_missing_executables_reported_before_io(source, required, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(SystemExit) as error:
        main(["count", *source, "--fasta", "ref.fa", "--panel", "panel.npz", "-o", str(tmp_path / "out.npz")])
    msg = capsys.readouterr().err
    assert error.value.code != 0 and "PATH" in msg
    assert {name for name in ("fastq-dump", "minimap2", "samtools", "bcftools") if name in msg} == required
    assert not (tmp_path / "out.npz").exists()


def test_pack_multiallelic_ad_and_legacy_storage_types():
    panel = Panel((1 << 29) + np.array([11, 22, 33]), np.full(3, 0.3))
    lines = [b"chr1\t11\t8,2,3,.\n", b"chr1\t22\t0,.\n", b"chr1\t33\t70000\n",
             b"chr1\t34\t1,2\n", b"chrM\t11\t3,4\n"]
    packed = pack_ad(lines, panel, {"chr1": 1}, "sample")
    assert packed["n_total"] == 2
    np.testing.assert_array_equal(packed["idx"], [0, 2])
    np.testing.assert_array_equal(packed["r"], [8, 65535])
    np.testing.assert_array_equal(packed["a"], [5, 0])
    assert packed["idx"].dtype == np.int32 and packed["a"].dtype == packed["r"].dtype == np.uint16


def test_upstream_tool_failure_survives_successful_consumer(tmp_path):
    commands = [[sys.executable, "-c", "import sys; sys.stderr.write('bad read file'); sys.exit(7)"],
                [sys.executable, "-c", "import sys; sys.stdin.buffer.read()"]]
    with pytest.raises(RuntimeError, match="status 7: bad read file"):
        pipeline(commands, tmp_path)


def test_sra_resolver_and_overlapping_ranges_share_blocks(monkeypatch):
    size = (4 << 20) + 13
    data = (b"ACGT" * ((size + 3) // 4))[:size]
    url = "https://example.invalid/run.sra"
    requests = []

    def upstream(req, timeout):
        if isinstance(req, str):
            assert "acc=SRR100" in req
            file = {"type": "sra", "size": size, "locations": [{"service": "ncbi", "link": url}]}
            return io.BytesIO(json.dumps({"result": [{"files": [file]}]}).encode())
        assert req.full_url == url
        start, end = map(int, req.get_header("Range").removeprefix("bytes=").split("-"))
        requests.append((start, end))
        response = io.BytesIO(data[start:end + 1])
        response.status = 206
        return response

    monkeypatch.setattr(rangeproxy, "urlopen", upstream)
    downloaded = []
    with rangeproxy.cached_run("SRR100", on_download=downloaded.append) as local:
        with urlopen(Request(local, method="HEAD")) as head:
            assert int(head.headers["Content-Length"]) == size
        for lo, hi in [(0, 40), (4 << 20, size - 1), ((4 << 20) - 8, size - 4)]:
            with urlopen(Request(local, headers={"Range": f"bytes={lo}-{hi}"})) as response:
                assert response.status == 206
                assert response.read() == data[lo:hi + 1]
    assert requests == [(0, (4 << 20) - 1), (4 << 20, size - 1)]
    assert downloaded == [4 << 20, 13]


def test_segment_ranges_and_read_groups():
    ranges = list(segments.spot_ranges(1003, 200))
    assert ranges[:2] == [("s00", 1, 20), ("s01", 101, 120)]
    assert ranges[-1] == ("s09", 903, 922)
    assert list(segments.spot_ranges(3, 20)) == [("s03", 1, 1), ("s06", 2, 2), ("s09", 3, 3)]
    fq = io.BytesIO()
    segments.tagged_fastq(io.BytesIO(b"@spot/1 extra words\nAAA\n+\n!!!\n"), fq, "s00")
    assert fq.getvalue() == b"@s00_spot/1 extra words\nAAA\n+\n!!!\n"
    out = io.BytesIO()
    segments.tag_alignments(io.BytesIO(b"@HD\tVN:1.6\ns00_spot\t4\t*\n"), out, ["s00"])
    assert out.getvalue() == b"@HD\tVN:1.6\n@RG\tID:s00\tSM:s00\ns00_spot\t4\t*\tRG:Z:s00\n"
    panel = Panel((1 << 29) + np.array([11]), np.full(1, 0.3))
    packed = pack_ad([b"chr1\t11\t8,2\t.\t4,1,3\n"], panel, {"chr1": 1}, "sample")
    np.testing.assert_array_equal(packed["r"], [12])
    np.testing.assert_array_equal(packed["a"], [6])


def test_csra_reuses_local_vdb_reference(tmp_path, monkeypatch):
    work = tmp_path / "work"
    work.mkdir()
    shared = tmp_path / "shared"
    shared.mkdir()
    known = shared / "CM000663.1"
    known.write_bytes(b"cached")
    settings, repo = segments.configure_refseq(work, shared)
    assert str(repo) in settings.read_text()
    monkeypatch.setattr(segments, "metadata", lambda *args: "CM000663.1,6\nNC_000002.11,5\n")
    monkeypatch.setattr(segments.shutil, "which", lambda name: name)

    def fetch(url, timeout):
        assert url.endswith("/NC_000002.11")
        return io.BytesIO(b"fresh")

    monkeypatch.setattr(segments, "urlopen", fetch)
    downloaded = []
    segments.fill_refseq("http://local", {}, repo, downloaded.append)
    assert (repo / "refseq" / known.name).resolve() == known
    assert (repo / "refseq" / "NC_000002.11").read_bytes() == b"fresh"
    assert downloaded == [5]


def test_segment_spot_count_falls_back_to_sra_stat(monkeypatch):
    def metadata(command, env, timeout):
        if command[0] == "vdb-dump":
            return "not a SEQ record"
        return '<SRAStat><Run spot_count="1003"><AlignInfo><Ref name="NC_000001.10"/></AlignInfo></Run></SRAStat>'

    monkeypatch.setattr(segments, "metadata", metadata)
    assert segments.spot_info("local", {}) == (1003, True)


@pytest.mark.parametrize(("csra", "has_cache"), [(False, False), (True, False), (True, True)])
def test_remote_segments_select_proxy_and_spot_budget(tmp_path, monkeypatch, csra, has_cache):
    calls, fetched, refs = [], [], []

    @contextmanager
    def cached_run(acc, **kwargs):
        calls.append((acc, kwargs))
        yield "http://127.0.0.1/archive"

    def pipeline(commands, work, consume):
        command = commands[0]
        assert command[0] == "fastq-dump"
        fetched.append((int(command[2]), int(command[4])))
        consume(io.BytesIO(b"@spot\nAAA\n+\n!!!\n"))

    monkeypatch.setattr(segments, "cached_run", cached_run)
    monkeypatch.setattr(segments, "spot_info", lambda *args: (1003, csra))
    monkeypatch.setattr(segments, "fill_refseq", lambda *args: refs.append(args))
    cache = tmp_path / "cache" if has_cache else None
    if cache is not None:
        cache.mkdir()
    path, tags = segments.fetch_spots("SRR100", 200, tmp_path, pipeline, refseq_dir=cache)
    assert calls == [
        ("SRR100", {"block_size": 1048576}),
        ("SRR100", {"block_size": 1048576, "read_ahead": not csra}),
    ]
    assert len(refs) == int(csra and not has_cache)
    assert fetched == [(start, end) for _, start, end in segments.spot_ranges(1003, 200)]
    assert path.read_bytes().count(b"@s") == len(tags) == 10


@pytest.mark.parametrize("use_index", [False, True])
def test_count_run_passes_short_seed_for_fasta_and_omits_for_prebuilt_index(tmp_path, monkeypatch, use_index):
    fasta = tmp_path / "ref.fa"
    fasta.write_text(">chr1\nACGTACGT\n", encoding="ascii")
    Path(f"{fasta}.fai").write_text("chr1\t8\t6\t8\t9\n", encoding="ascii")
    fq = tmp_path / "reads.fq"
    fq.write_text("@r1\nACGT\n+\n!!!!\n", encoding="ascii")
    mmi = tmp_path / "ref.mmi"
    mmi.write_bytes(b"MMI\x02")
    panel_path = tmp_path / "panel.npz"
    save_npz(panel_path, key=(1 << 29) + np.array([2], dtype=np.int64), af=np.array([0.5]))

    seen = []

    def fake_pipeline(commands, work, consume=None):
        seen.append(commands)
        if consume is not None:
            return consume([b"chr1\t2\t4,1\n"])
        return None

    monkeypatch.setattr(count_mod, "require_tools", lambda *args, **kwargs: None)
    monkeypatch.setattr(count_mod, "pipeline", fake_pipeline)
    out = tmp_path / "out.npz"
    count_run(panel_path=panel_path, fasta=fasta, output=out, fastq=[fq],
              index=mmi if use_index else None, threads=2, enable_species_screen=False)
    mm2_cmd = seen[0][0]
    if use_index:
        assert mm2_cmd == ["minimap2", "-ax", "splice:sr", "-t", "2", "--secondary=no", mmi.resolve(), fq.resolve()]
    else:
        assert mm2_cmd == ["minimap2", "-ax", "splice:sr", "-k", "14", "-w", "5", "-t", "2", "--secondary=no",
                           fasta.resolve(), fq.resolve()]
