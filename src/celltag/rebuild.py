"""Rebuild the extended reference from Broad Birdseed calls and public read profiles."""

import csv
import hashlib
import json
import re
import sys
import tarfile
from collections import defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack, contextmanager
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from urllib.parse import urlparse
from urllib.request import urlopen

import numpy as np

from .formats import Panel, integers, save_npz


BIRDSEED_SUFFIX = ".birdseed.data.txt"
PROBE_PREFIX = b"SNP_A-"
FORBIDDEN = re.compile(r"CVCL_0030|\bHeLa\b", re.IGNORECASE)


def read_tsv(path, columns):
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if not set(columns).issubset(reader.fieldnames or []):
            raise ValueError(f"{path.name} requires columns {', '.join(columns)}")
        rows = list(reader)
    for row in rows:
        if None in row or None in row.values():
            raise ValueError(f"{path.name} contains a malformed row")
        if any(FORBIDDEN.search(value) for value in row.values()):
            raise ValueError(f"{path.name} contains an excluded reference")
    return rows


@contextmanager
def verified_archive(source, manifest, work_parent):
    expected_hash = manifest["sha256"]
    expected_size = manifest["bytes"]
    if not isinstance(expected_hash, str) or not re.fullmatch(r"[a-f0-9]{64}", expected_hash):
        raise ValueError("birdseed.json requires a lowercase SHA-256")
    if not isinstance(expected_size, int) or expected_size < 1:
        raise ValueError("birdseed.json requires a positive archive size")
    if source is None:
        source = manifest["url"]

    def verify(handle, target=None):
        digest = hashlib.sha256()
        size = 0
        while chunk := handle.read(1 << 20):
            size += len(chunk)
            if size > expected_size:
                raise ValueError("Birdseed archive exceeds the bundle's expected size")
            digest.update(chunk)
            if target is not None:
                target.write(chunk)
        if size != expected_size or digest.hexdigest() != expected_hash:
            raise ValueError("Birdseed archive size or SHA-256 does not match birdseed.json")

    scheme = urlparse(source).scheme
    if scheme in {"http", "https"}:
        with TemporaryDirectory(prefix=".celltag-birdseed-", dir=work_parent) as work:
            path = Path(work) / "birdseed.tar.gz"
            with urlopen(source, timeout=120) as remote, path.open("wb") as handle:
                verify(remote, handle)
            with path.open("rb") as handle:
                yield handle
    else:
        with open(source, "rb") as handle:
            verify(handle)
            handle.seek(0)
            yield handle


def load_probe_map(path, panel):
    with np.load(path, allow_pickle=False) as archive:
        panel.check_id(archive)
        numbers = integers(archive["probe_id"], "probe_id")
        idx = integers(archive["idx"], "probe indices")
        b_is_alt = integers(archive["b_is_alt"], "b_is_alt")
    panel.check_indices(idx)
    if (not len(numbers) or idx.shape != numbers.shape or b_is_alt.shape != numbers.shape
            or np.any(numbers < 0) or len(np.unique(numbers)) != len(numbers)
            or not np.isin(b_is_alt, [0, 1]).all()):
        raise ValueError("invalid Birdseed probe map")
    lut = np.full(numbers.max() + 1, -1, np.int32)
    lut[numbers] = np.arange(len(numbers), dtype=np.int32)
    return idx, b_is_alt.astype(bool), lut


def parse_calls(payload, lut, b_is_alt):
    expected_rows = payload.count(PROBE_PREFIX)
    if expected_rows != payload.count(b"\n") + (not payload.endswith(b"\n")):
        payload = b"\n".join(line for line in payload.splitlines() if line.startswith(PROBE_PREFIX))
    if not expected_rows:
        raise ValueError("Birdseed member contains no SNP_A calls")
    data = np.fromstring(payload.replace(PROBE_PREFIX, b""), dtype=np.float64, sep=" ")
    if data.size != expected_rows * 3:
        raise ValueError("invalid Birdseed probe, call or confidence fields")
    probes, calls, confidence = data.reshape(-1, 3).T
    if (not np.all(np.isfinite(probes))
            or np.any((probes < 0) | (probes != np.floor(probes)))
            or not np.isin(calls, [-1, 0, 1, 2]).all()):
        raise ValueError("invalid Birdseed probe IDs or genotype calls")
    kept = (probes < len(lut)) & (calls >= 0) & (confidence <= 0.1)
    lookup = lut[probes[kept].astype(np.int64)]
    mapped = lookup >= 0
    positions = lookup[mapped]
    calls = calls[kept][mapped].astype(np.int8)
    result = np.full(len(b_is_alt), -1, np.int8)
    result[positions] = np.where(b_is_alt[positions], calls, 2 - calls)
    return result


def initialize_worker(lut, b_is_alt):
    global worker_lut, worker_b_is_alt
    worker_lut, worker_b_is_alt = lut, b_is_alt


def parse_member(payload):
    return parse_calls(payload, worker_lut, worker_b_is_alt)


def read_birdseed(handle, sample_ids, lut, b_is_alt, threads):
    calls = {}
    seen = set()
    pending = deque()

    def store(sample, parsed):
        calls[sample] = parsed
        if len(calls) % 100 == 0:
            print(f"Read {len(calls)}/{len(sample_ids)} Birdseed arrays", file=sys.stderr, flush=True)

    with ExitStack() as stack:
        archive = stack.enter_context(tarfile.open(fileobj=handle, mode="r|gz", bufsize=1 << 20))
        workers = None
        if threads > 1:
            workers = stack.enter_context(ProcessPoolExecutor(
                max_workers=threads, initializer=initialize_worker, initargs=(lut, b_is_alt)
            ))
        for member in archive:
            basename = PurePosixPath(member.name).name
            if not member.isfile() or not basename.endswith(BIRDSEED_SUFFIX):
                continue
            sample = basename.removesuffix(BIRDSEED_SUFFIX)
            if sample not in sample_ids:
                continue
            if sample in seen:
                raise ValueError(f"duplicate Birdseed member for {sample}")
            seen.add(sample)
            with archive.extractfile(member) as payload:
                payload.readline()
                payload.readline()
                data = payload.read()
            if workers is None:
                store(sample, parse_calls(data, lut, b_is_alt))
                continue
            pending.append((sample, workers.submit(parse_member, data)))
            if len(pending) >= threads * 2:
                first, future = pending.popleft()
                store(first, future.result())
        while pending:
            first, future = pending.popleft()
            store(first, future.result())

    if missing := sample_ids - seen:
        raise ValueError(f"missing {len(missing)} Birdseed arrays, including {min(missing)}")
    return calls


def merge_calls(target, indices, incoming):
    previous = target[indices]
    valid = incoming >= 0
    conflict = valid & (previous >= 0) & (previous != incoming)
    fill = valid & (previous < 0)
    target[indices[conflict]] = -1
    target[indices[fill]] = incoming[fill]


def load_read_profiles(path, panel, entry_ids):
    by_entry = defaultdict(list)
    with np.load(path, allow_pickle=False) as archive:
        panel.check_id(archive)
        stray = integers(archive["stray_idx"], "stray_idx")
        panel.check_indices(stray)
        tracks = archive["entry_id"]
        if tracks.ndim != 1 or tracks.dtype.kind != "U" or not set(tracks).issubset(entry_ids):
            raise ValueError("public read profiles contain unknown entry IDs")
        for i, entry in enumerate(tracks):
            idx = integers(archive[f"idx|{i}"], "read-call indices")
            g = integers(archive[f"g|{i}"], "read calls")
            strict_idx = integers(archive[f"strict_idx|{i}"], "read-mask indices")
            strict_g = integers(archive[f"strict_g|{i}"], "read-mask calls")
            panel.check_indices(idx)
            panel.check_indices(strict_idx)
            if idx.shape != g.shape or strict_idx.shape != strict_g.shape:
                raise ValueError(f"read profile {i} contains mismatched vector lengths")
            if not np.isin(g, [-1, 0, 1, 2]).all() or not np.isin(strict_g, [0, 2]).all():
                raise ValueError(f"read profile {i} contains invalid calls")
            by_entry[entry].append((idx, g.astype(np.int8), strict_idx, strict_g.astype(np.int8)))
    return by_entry, stray


def assemble_row(row, samples, calls, probe_idx, profiles, stray, array_mask, read_genotypes):
    mask = np.full_like(row, -1)
    if samples:
        array_calls = calls[samples[0]].copy()
        local = np.arange(len(array_calls))
        for sample in samples[1:]:
            merge_calls(array_calls, local, calls[sample])
        row[probe_idx] = array_calls
        if array_mask:
            hom = (array_calls == 0) | (array_calls == 2)
            mask[probe_idx[hom]] = array_calls[hom]
    for idx, g, strict_idx, strict_g in profiles:
        if read_genotypes:
            merge_calls(row, idx, g)
        merge_calls(mask, strict_idx, strict_g)
    if not np.any(mask >= 0):
        hom = (row == 0) | (row == 2)
        mask[hom] = row[hom]
    mask[stray] = -1
    strict_idx = np.flatnonzero(mask >= 0).astype(np.int32)
    return strict_idx, mask[strict_idx]


def rebuild_panel(public_bundle, output, birdseed_tar=None, preserve_benchmark_groups=False, threads=1):
    bundle = Path(public_bundle)
    output = Path(output)
    if output.resolve().is_relative_to(bundle.resolve()):
        raise ValueError("write the rebuilt reference outside the public bundle")
    if birdseed_tar is not None:
        birdseed_tar = str(birdseed_tar)
        if not urlparse(birdseed_tar).scheme and output.resolve() == Path(birdseed_tar).resolve():
            raise ValueError("use a different path for the Birdseed input and the reference output")
    with (bundle / "birdseed.json").open(encoding="utf-8") as handle:
        manifest = json.load(handle)
    entries = read_tsv(bundle / "cellosaurus_mapping.tsv", (
        "entry_id", "cellosaurus_id", "name", "donor_group", "ref_ok", "array_mask", "read_genotypes",
        "benchmark_id", "benchmark_name", "benchmark_group",
    ))
    all_ids = {entry["entry_id"] for entry in entries}
    if (not entries or "" in all_ids or len(all_ids) != len(entries)
            or any(entry["ref_ok"] not in {"0", "1"} or entry["array_mask"] not in {"0", "1"}
                   or entry["read_genotypes"] not in {"0", "1"}
                   for entry in entries)):
        raise ValueError("invalid reference metadata")
    rows = entries if preserve_benchmark_groups else [entry for entry in entries if entry["ref_ok"] == "1"]
    prefix = "benchmark_" if preserve_benchmark_groups else ""
    ids = [entry["benchmark_id" if prefix else "entry_id"] for entry in rows]
    if not ids or "" in ids or len(set(ids)) != len(ids):
        raise ValueError("reference output needs unique nonempty row IDs")

    sample_rows = read_tsv(bundle / "birdseed_samples.tsv", ("sample", "entry_id"))
    row_set = {entry["entry_id"] for entry in rows}
    seen_samples = set()
    by_entry = defaultdict(list)
    for mapping in sample_rows:
        sample, entry_id = mapping["sample"], mapping["entry_id"]
        benchmark_only = mapping.get("benchmark_only", "0")
        if not sample or sample in seen_samples or entry_id not in all_ids:
            raise ValueError("invalid or duplicate Birdseed sample mapping")
        if benchmark_only not in {"0", "1"}:
            raise ValueError("Birdseed benchmark_only must be 0 or 1")
        seen_samples.add(sample)
        if entry_id in row_set and (preserve_benchmark_groups or benchmark_only == "0"):
            by_entry[entry_id].append(sample)

    with np.load(bundle / "panel_sites_v2.npz", allow_pickle=False) as archive:
        panel = Panel.from_archive(archive)
    probe_idx, b_is_alt, lut = load_probe_map(bundle / "array_probe_map.npz", panel)
    profiles, stray = load_read_profiles(bundle / "public_read_profiles.npz", panel, all_ids)
    if row_set - (by_entry.keys() | profiles.keys()):
        raise ValueError("some reference entries have no Birdseed arrays or public read profiles")
    sample_ids = {sample for samples in by_entry.values() for sample in samples}
    with verified_archive(birdseed_tar, manifest, output.parent) as handle:
        calls = read_birdseed(handle, sample_ids, lut, b_is_alt, threads)

    n_sites = len(panel.key)
    G = np.full((len(rows), n_sites), -1, np.int8)
    masks = {}
    for i, (entry, ref_id) in enumerate(zip(rows, ids)):
        key = entry["entry_id"]
        ix, g = assemble_row(G[i], by_entry[key], calls, probe_idx, profiles[key], stray,
                             entry["array_mask"] == "1", entry["read_genotypes"] == "1")
        masks[f"idx|{ref_id}"] = ix
        masks[f"g|{ref_id}"] = g
    coordinate_arrays = {"key_grch38": panel.key_grch38} if panel.key_grch38 is not None else {}
    name_key = "benchmark_name" if preserve_benchmark_groups else "name"
    group_key = "benchmark_group" if preserve_benchmark_groups else "donor_group"
    save_npz(output, key=panel.key, af=panel.af, **coordinate_arrays, panel_id=panel.identifier, G=G,
             ids=np.asarray(ids), names=np.asarray([entry[name_key] for entry in rows]),
             groups=np.asarray([entry[group_key] for entry in rows]),
             ref_ok=np.asarray([int(entry["ref_ok"]) for entry in rows], dtype=np.uint8), **masks)
