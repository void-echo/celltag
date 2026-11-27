"""Ten spot-number windows for remote SRA archives."""
import os
import re
import shutil
import subprocess
import sys
from urllib.request import urlopen
from xml.etree import ElementTree

from .rangeproxy import cached_run

NSEG = 10
BLOCK_SIZE = 1 << 20
REFSEQ_NAME = re.compile(r"[A-Z][A-Z0-9_]*\d(?:\.\d+)?")


def spot_ranges(total, budget):
    """Start at the beginning of each tenth, clipping each window to that tenth."""
    width = max(1, budget // NSEG)
    for i in range(NSEG):
        start, last = 1 + i * total // NSEG, (i + 1) * total // NSEG
        if start <= last:
            yield f"s{i:02d}", start, min(start + width - 1, last)


def metadata(command, env, timeout):
    return subprocess.run(command, env=env, check=True, capture_output=True,
                          timeout=timeout, text=True).stdout


def spot_info(url, env):
    try:
        info = metadata(["vdb-dump", "--info", url], env, 40)
        match = re.search(r"^SEQ\s*:\s*([\d ,]+)", info, re.MULTILINE)
        if match:
            count = int(re.sub(r"[ ,]", "", match[1]))
            if count > 0:
                return count, bool(re.search(r"^PRIM", info, re.MULTILINE))
    except (subprocess.SubprocessError, ValueError):
        pass
    try:
        doc = ElementTree.fromstring(metadata(["sra-stat", "--quick", "--xml", url], env, 120))
        run = next(doc.iter("Run"))
        total = int(run.attrib["spot_count"])
        if total > 0:
            return total, next(doc.iter("Ref"), None) is not None
    except (subprocess.SubprocessError, ElementTree.ParseError, StopIteration, KeyError, ValueError):
        pass
    raise RuntimeError("cannot determine the SRA spot count")


def fill_refseq(url, env, repo, on_download=None):
    if shutil.which("align-info") is None:
        raise ValueError("missing executable on PATH: align-info (required for cSRA)")
    try:
        info = metadata(["align-info", url], env, 300)
    except subprocess.SubprocessError as exc:
        raise RuntimeError("could not list the external RefSeqs for this cSRA run") from exc
    local = repo / "refseq"
    local.mkdir(parents=True, exist_ok=True)
    refs = {line.split(",", 1)[0].strip() for line in info.splitlines() if line}
    for ref in sorted(refs):
        if REFSEQ_NAME.fullmatch(ref) and not (local / ref).is_file():
            with urlopen(f"https://sra-download.ncbi.nlm.nih.gov/traces/refseq/{ref}", timeout=120) as source:
                with (local / ref).open("wb") as destination:
                    while chunk := source.read(1 << 20):
                        if on_download is not None:
                            on_download(len(chunk))
                        destination.write(chunk)


def configure_refseq(work, refseq_dir=None):
    settings = work / "user-settings.mkfg"
    repo = work / "sra-repo"
    settings.write_text(f'/repository/user/main/public/root = "{repo}"\n'
                        '/repository/user/main/public/apps/refseq/volumes/refseq = "refseq"\n')
    if refseq_dir is not None:
        local = repo / "refseq"
        local.mkdir(parents=True, exist_ok=True)
        for source in sorted(refseq_dir.iterdir()):
            if REFSEQ_NAME.fullmatch(source.name) and source.is_file():
                (local / source.name).symlink_to(source)
    return settings, repo


def tagged_fastq(source, dest, tag):
    prefix = b"@" + tag.encode() + b"_"
    n = 0
    for n, line in enumerate(source, 1):
        dest.write(prefix + line[1:] if n % 4 == 1 else line)
    if n % 4:
        raise RuntimeError(f"truncated FASTQ from SRA segment {tag}")


def fetch_spots(acc, spots, work, pipeline, on_download=None, refseq_dir=None):
    try:
        settings, repo = configure_refseq(work, refseq_dir)
        env = dict(os.environ, NCBI_SETTINGS=str(settings),
                   NO_PROXY="127.0.0.1,localhost", no_proxy="127.0.0.1,localhost")
        for pk in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"):
            env.pop(pk, None)
        options = {"on_download": on_download} if on_download is not None else {}
        with cached_run(acc, block_size=BLOCK_SIZE, **options) as url:
            total, csra = spot_info(url, env)
            if csra and refseq_dir is None:
                fill_refseq(url, env, repo, on_download)
        ranges = list(spot_ranges(total, spots))
        path = work / "segments.fq"
        with path.open("wb") as dest, cached_run(acc, block_size=BLOCK_SIZE, read_ahead=not csra, **options) as url:
            for tag, start, end in ranges:
                command = ["fastq-dump", "-N", str(start), "-X", str(end), "--stdout",
                           "--split-spot", "--skip-technical", "--minReadLen", "30", url]
                pipeline([command], work, lambda source: tagged_fastq(source, dest, tag))
        return path, [tag for tag, _, _ in ranges]
    except OSError as exc:
        raise RuntimeError(f"could not stream segmented SRA reads for {acc}: {exc}") from exc


def tag_alignments(source, destination, tags):
    for row in source:
        if not row.startswith(b"@"):
            break
        destination.write(row)
    else:
        row = b""
    for tag in tags:
        destination.write(f"@RG\tID:{tag}\tSM:{tag}\n".encode())
    while row:
        tag = row.split(b"_", 1)[0]
        destination.write(row.rstrip(b"\n") + b"\tRG:Z:" + tag + b"\n")
        row = source.readline()


if __name__ == "__main__":
    tag_alignments(sys.stdin.buffer, sys.stdout.buffer, sys.argv[1:])
