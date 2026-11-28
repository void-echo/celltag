"""RNA-seq and DNA counting pipeline with GRCh37/GRCh38 dual-assembly and species screening."""

import gzip
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import zlib
from array import array
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from . import segments
from .formats import Panel, integers, normalize_assembly, save_npz
from .qc import DEFAULT_MARKERS, classify_species, load_species_markers, screen_fastq_files
from .rangeproxy import cached_run

CAP = 4_000_000  # 21_ad_to_npz.py: human site set, including deep reference runs

# Standard RefSeq / GenBank autosome accessions for GRCh37 and GRCh38
_GRCH37_NC = {f"NC_{i:06d}.10": i for i in range(1, 23)} | {f"CM{662 + i:06d}.1": i for i in range(1, 23)}
_GRCH38_NC = {f"NC_{i:06d}.11": i for i in range(1, 23)} | {f"CM{662 + i:06d}.2": i for i in range(1, 23)}


def require_tools(sra, bam, sample_segments=False):
    tools = ["samtools", "bcftools"]
    if not bam:
        tools.append("minimap2")
    if sra:
        tools.append("fastq-dump")
    if sample_segments:
        tools.extend(["vdb-dump", "sra-stat"])
    missing = [tool for tool in tools if shutil.which(tool) is None]
    if missing:
        hint = " (fastq-dump is part of the SRA Toolkit)" if "fastq-dump" in missing else ""
        raise ValueError(f"missing executable(s) on PATH: {', '.join(missing)}{hint}")


def pipeline(commands, work, consume=None):
    """Stream between stages and check every exit status, including the read producer."""
    processes = []
    logs = []
    result = None
    with ExitStack() as stack:
        try:
            for i, command in enumerate(commands):
                log = stack.enter_context(tempfile.TemporaryFile(dir=work))
                logs.append(log)
                previous = processes[-1].stdout if processes else None
                pipe = i < len(commands) - 1 or consume is not None
                env = None
                if command[0] == "fastq-dump":
                    env = dict(os.environ, NCBI_SETTINGS=str(work / "user-settings.mkfg"),
                               NO_PROXY="127.0.0.1,localhost", no_proxy="127.0.0.1,localhost")
                    if any(str(arg).startswith("http://127.0.0.1:") for arg in command):
                        for pk in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"):
                            env.pop(pk, None)
                proc = subprocess.Popen(command, stdin=previous, stderr=log, env=env,
                                        stdout=subprocess.PIPE if pipe else subprocess.DEVNULL)
                processes.append(proc)
                if previous is not None:
                    previous.close()
            if consume is not None:
                with processes[-1].stdout as output:
                    result = consume(output)
            codes = [proc.wait() for proc in processes]
            failed = [i for i, code in enumerate(codes) if code]
            if failed:
                i = next((i for i in failed if codes[i] != -signal.SIGPIPE), failed[0])
                log = logs[i]
                log.seek(max(0, log.seek(0, os.SEEK_END) - 4096))
                detail = log.read().decode(errors="replace").strip()
                stage = " ".join(str(arg) for arg in commands[i][:2])
                raise RuntimeError(f"{stage} exited with status {codes[i]}: {detail}")
        finally:
            for proc in processes:
                if proc.stdout is not None:
                    proc.stdout.close()
                if proc.poll() is None:
                    proc.kill()
            for proc in processes:
                proc.wait()
    return result


def chromosome_map(archive, panel):
    codes = np.unique(panel.key >> 29)
    if "chr_names" not in archive.files and "chr_codes" not in archive.files:
        return {str(code): int(code) for code in codes}
    names = archive["chr_names"].astype(str)
    values = integers(archive["chr_codes"], "chr_codes")
    if names.shape != values.shape or len(set(names)) != len(names) or len(set(values)) != len(values):
        raise ValueError("chr_names and chr_codes must be parallel, unique vectors")
    if not set(codes).issubset(values):
        raise ValueError("panel contains chromosome codes missing from chr_codes")
    return dict(zip(names, values.tolist()))


def fasta_contigs(fasta):
    """Read contig names from fasta.fai if present, else scan '>' headers."""
    fai = Path(f"{fasta}.fai")
    if fai.is_file():
        return [line.split("\t", 1)[0] for line in fai.read_text(encoding="utf-8", errors="replace").splitlines() if line]
    opener = gzip.open if str(fasta).endswith(".gz") else open
    contigs = []
    with opener(fasta, "rt", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if line.startswith(">"):
                contigs.append(line[1:].split()[0])
    return contigs


def match_fasta_chromosomes(base_cmap, contigs):
    """Map actual FASTA autosome contig names (1..22, chr1..chr22, NC_*, hs_*) to panel codes."""
    if not contigs:
        return base_cmap
    code_by_alias = {}
    for name, code in base_cmap.items():
        code_by_alias[name] = code
        raw = re.sub(r"^(hs_|chr)", "", name)
        code_by_alias[raw] = code
        code_by_alias[f"chr{raw}"] = code
        code_by_alias[f"hs_{raw}"] = code
        code_by_alias[f"hs_chr{raw}"] = code
    for acc, code in (_GRCH37_NC | _GRCH38_NC).items():
        if code in base_cmap.values():
            code_by_alias[acc] = code

    matched = {}
    seen_codes = set()
    for contig in contigs:
        code = code_by_alias.get(contig)
        if code is not None and code not in seen_codes:
            matched[contig] = code
            seen_codes.add(code)
    return matched if matched else base_cmap


def write_targets(path, panel, cmap, assembly=None):
    coord_keys, _ = panel.assembly_keys(assembly)
    with path.open("w", encoding="ascii") as handle:
        for chrom, code in cmap.items():
            lo, hi = np.searchsorted(coord_keys, [code << 29, (code + 1) << 29])
            positions = coord_keys[lo:hi] & ((1 << 29) - 1)
            handle.writelines(f"{chrom}\t{pos}\n" for pos in positions)
    return path


def pack_ad(lines, panel, cmap, sample_id, assembly=None):
    # 20_genotype_run.sh sums all non-reference AD channels before mapping to panel indices.
    coord_keys, panel_indices = panel.assembly_keys(assembly)
    keys, ref, alt = array("q"), array("q"), array("q")
    for line in lines:
        chrom, pos, *depths = line.decode("utf-8").rstrip("\n").split("\t")
        if chrom not in cmap:
            continue
        r, a = 0, 0
        for group in depths:
            ads = [0 if value == "." else int(value) for value in group.split(",")]
            r += ads[0]
            a += sum(ads[1:])
        if r + a > 0:
            keys.append((cmap[chrom] << 29) | int(pos))
            ref.append(r)
            alt.append(a)
    k = np.asarray(keys, dtype=np.int64)
    pos_in_coord = np.searchsorted(coord_keys, k)
    pos_in_coord[pos_in_coord >= len(coord_keys)] = 0
    ok = coord_keys[pos_in_coord] == k
    idx = panel_indices[pos_in_coord[ok]]
    r = np.asarray(ref)[ok]
    a = np.asarray(alt)[ok]
    if len(idx) > 1 and np.any(idx[1:] <= idx[:-1]):
        order = np.argsort(idx, kind="stable")
        idx, r, a = idx[order], r[order], a[order]
    n_total = len(idx)
    if n_total > CAP:
        sel = np.sort(np.random.default_rng(zlib.crc32(sample_id.encode())).choice(n_total, CAP, replace=False))
        idx, r, a = idx[sel], r[sel], a[sel]
    return dict(idx=idx.astype(np.int32), r=np.minimum(r, 65535).astype(np.uint16),
                a=np.minimum(a, 65535).astype(np.uint16), n_total=np.int64(n_total))


def _competitive_bam_species(sorted_bam, work):
    """If BAM header contains mouse contigs (mm_* or GRCm*), tally mapped human vs mouse reads."""
    out = subprocess.run(["samtools", "idxstats", str(sorted_bam)], cwd=work,
                         capture_output=True, text=True, check=False)
    if out.returncode != 0:
        # Build quick index if needed only when header has mm_ contigs
        hdr = subprocess.run(["samtools", "view", "-H", str(sorted_bam)], cwd=work,
                             capture_output=True, text=True, check=False).stdout
        if "SN:mm_" not in hdr and "SN:GRCm" not in hdr:
            return None
        subprocess.run(["samtools", "index", str(sorted_bam)], cwd=work, check=False)
        out = subprocess.run(["samtools", "idxstats", str(sorted_bam)], cwd=work,
                             capture_output=True, text=True, check=False)
        if out.returncode != 0:
            return None
    n_hs, n_mm, has_mm = 0, 0, False
    for line in out.stdout.splitlines():
        parts = line.split("\t")
        if len(parts) < 3:
            continue
        sn, mapped = parts[0], int(parts[2])
        if sn.startswith(("mm_", "GRCm")):
            has_mm = True
            n_mm += mapped
        elif sn != "*" and not sn.startswith("ERCC"):
            n_hs += mapped
    return classify_species(n_hs, n_mm) if has_mm else None


def input_file(path):
    path = Path(path).resolve()
    if not path.is_file():
        raise ValueError(f"input file does not exist: {path}")
    return path


def count_run(*, panel_path, fasta, output, sra=None, fastq=None, bam=None, index=None,
              sites=None, spots=2_000_000, threads=4, sample_id=None, sample_segments=False,
              on_download=None, refseq_dir=None, assembly="GRCh37", species_markers=None,
              enable_species_screen=True):
    asm = normalize_assembly(assembly)
    if sample_segments and not sra:
        raise ValueError("--segments requires --sra")
    if sample_segments and spots < segments.NSEG:
        raise ValueError("--segments requires at least ten --spots")
    if refseq_dir is not None:
        refseq_dir = Path(refseq_dir).resolve()
        if not sra or not refseq_dir.is_dir():
            raise ValueError("--refseq-dir requires --sra and a directory of local VDB RefSeq objects")
    require_tools(sra, bam, sample_segments)
    fasta = input_file(fasta)
    if fastq and len(fastq) > 2:
        raise ValueError("--fastq takes one file or a pair of mate files")
    reads = [input_file(path) for path in fastq or []]
    if bam:
        bam = input_file(bam)
    align_ref = input_file(index) if index else fasta
    targets = input_file(sites) if sites else None
    marker_path = None
    if enable_species_screen:
        if species_markers is not None:
            marker_path = input_file(species_markers)
        elif DEFAULT_MARKERS.is_file():
            marker_path = DEFAULT_MARKERS
    if sample_id is None:
        sample_id = sra or Path((bam or reads[0]).name.removesuffix(".gz")).stem
    with np.load(panel_path, allow_pickle=False) as archive:
        panel = Panel.from_archive(archive, assembly=asm)
        base_cmap = chromosome_map(archive, panel)

    with tempfile.TemporaryDirectory(dir=Path(output).resolve().parent, prefix=".celltag-") as directory:
        work = Path(directory)
        if not Path(f"{fasta}.fai").is_file() or (fasta.suffix == ".gz" and not Path(f"{fasta}.gzi").is_file()):
            link = work / ("reference" + "".join(fasta.suffixes))
            link.symlink_to(fasta)
            pipeline([["samtools", "faidx", link]], work)
            fasta = link
        cmap = match_fasta_chromosomes(base_cmap, fasta_contigs(fasta))
        if targets is None:
            targets = write_targets(work / "sites.tsv", panel, cmap, assembly=asm)
        sorted_bam = work / "sorted.bam"
        species_json = work / "species.json"
        tags = []
        if sample_segments:
            segmented_fastq, tags = segments.fetch_spots(sra, spots, work, pipeline, on_download, refseq_dir)
            reads = [segmented_fastq]
        elif refseq_dir is not None:
            segments.configure_refseq(work, refseq_dir)
        with ExitStack() as stack:
            commands = []
            if sra and not sample_segments:
                url = stack.enter_context(cached_run(sra, on_download=on_download))
                commands.append(["fastq-dump", "-X", str(spots), "--stdout", "--split-spot",
                                 "--skip-technical", "--minReadLen", "30", url])
                if marker_path is not None:
                    commands.append([sys.executable, "-m", "celltag.qc",
                                     "--tee-species", str(species_json), "--markers", str(marker_path)])
            if not bam:
                seed_args = [] if index else ["-k", "14", "-w", "5"]
                commands.append(["minimap2", "-ax", "splice:sr", *seed_args, "-t", str(threads),
                                 "--secondary=no", align_ref, *(["-"] if sra and not sample_segments else reads)])
            if tags:
                commands.append([sys.executable, "-m", "celltag.segments", *tags])
            commands.extend([["samtools", "view", "-u", "-q", "20", "-F", "0x904", bam or "-"],
                             ["samtools", "sort", "-@", str(min(threads, 2)), "-m", "700M",
                              "-T", work / "srt", "-o", sorted_bam, "-"]])
            pipeline(commands, work)

        species_info = None
        if enable_species_screen:
            species_info = _competitive_bam_species(sorted_bam, work)
            if species_info is None and species_json.is_file():
                species_info = json.loads(species_json.read_text(encoding="utf-8"))
            elif species_info is None and reads and marker_path is not None:
                markers = load_species_markers(marker_path)
                if markers is not None:
                    species_info = screen_fastq_files(reads, markers)

        depth = 500 * (segments.NSEG if tags else 1)
        groups = [] if tags else ["--ignore-RG"]
        ad_format = r"%CHROM\t%POS[\t%AD]\n"
        commands = [["bcftools", "mpileup", "-A", "-f", fasta, "-T", targets, "-a", "AD",
                     "-q", "20", "-Q", "13", "-d", str(depth), "-I", *groups,
                     "--threads", str(min(threads, 2)), "-Ou", sorted_bam],
                    ["bcftools", "query", "-f", ad_format]]
        counts = pipeline(commands, work, lambda lines: pack_ad(lines, panel, cmap, sample_id, assembly=asm))
        extra = {"assembly": asm}
        if species_info is not None:
            mf = species_info.get("mouse_fraction")
            extra["mouse_fraction"] = np.float64(np.nan if mf is None else mf)
            extra["species_flag"] = str(species_info.get("species_flag", "undeterminable"))
            extra["n_human_markers"] = np.int64(species_info.get("n_human_markers", 0))
            extra["n_mouse_markers"] = np.int64(species_info.get("n_mouse_markers", 0))
        save_npz(output, **counts, sample_id=sample_id, panel_id=panel.identifier, **extra)
