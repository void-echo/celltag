"""Serve one SRA archive to fastq-dump through a bounded, run-local HTTP range cache."""

import json
import re
from contextlib import contextmanager
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from urllib.parse import urlencode
from urllib.request import Request, urlopen


def resolve_run(acc):
    if not re.fullmatch(r"[SED]RR[0-9]+", acc):
        raise ValueError(f"invalid SRA run accession {acc!r} (expected SRR, ERR or DRR and digits)")
    query = urlencode({"acc": acc, "filetype": "run", "location": "ncbi"})
    with urlopen(f"https://locate.ncbi.nlm.nih.gov/sdl/2/retrieve?{query}", timeout=60) as response:
        data = json.load(response)
    for result in data.get("result", []):
        for file in result.get("files", []):
            if "vdbcache" in file.get("type", "") or ".vdbcache" in file.get("name", ""):
                continue
            for location in file.get("locations", []):
                url = location.get("link", "")
                if location.get("service") == "ncbi" and url.startswith("https://"):
                    size = int(file.get("size") or 0)
                    if size <= 0:
                        with urlopen(Request(url, method="HEAD"), timeout=60) as head:
                            size = int(head.headers["Content-Length"])
                    if size > 0:
                        return url, size
    raise ValueError(f"NCBI has no downloadable SRA archive for {acc}")


@contextmanager
def cached_run(acc, *, block_size=4 << 20, read_ahead=False, on_download=None):
    # round3/scripts/rangeproxy.py: amortize small VDB reads over 4 MiB upstream blocks.
    url, size = resolve_run(acc)
    path = f"/{acc}.sra"

    @lru_cache(maxsize=64)
    def block(number):
        lo = number * block_size
        hi = min(size, lo + block_size) - 1
        req = Request(url, headers={"Range": f"bytes={lo}-{hi}"})
        with urlopen(req, timeout=120) as response:
            if response.status != 206 and not (response.status == 200 and hi - lo + 1 == size):
                raise OSError("upstream did not honor the byte range")
            data = response.read(hi - lo + 2)
        if on_download is not None:
            on_download(len(data))
        if len(data) != hi - lo + 1:
            raise OSError("incomplete upstream SRA block")
        return data

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def serve(self, head):
            if self.path.split("?", 1)[0] != path:
                self.send_error(404)
                return
            lo, hi = 0, size - 1
            rng = self.headers.get("Range")
            if rng:
                match = re.fullmatch(r"bytes=(\d*)-(\d*)", rng)
                if match and any(match.groups()):
                    start, end = match.groups()
                    lo = int(start) if start else max(0, size - int(end))
                    hi = min(hi, int(end)) if start and end else hi
                else:
                    lo = size
                if lo > hi:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
            if not head:
                try:
                    first = block(lo // block_size)
                except OSError:
                    self.send_error(502, "Could not read SRA range")
                    return
            self.send_response(206 if rng else 200)
            self.send_header("Content-Length", str(hi - lo + 1))
            self.send_header("Accept-Ranges", "bytes")
            if rng:
                self.send_header("Content-Range", f"bytes {lo}-{hi}/{size}")
            self.end_headers()
            if head:
                return
            try:
                for number in range(lo // block_size, hi // block_size + 1):
                    data = first if number == lo // block_size else block(number)
                    base = number * block_size
                    self.wfile.write(data[max(0, lo - base):hi - base + 1])
                if read_ahead and (number + 1) * block_size < size:
                    try:
                        block(number + 1)
                    except OSError:
                        pass  # a speculative fetch does not affect the current response
            except OSError:
                self.close_connection = True

        def do_HEAD(self):
            self.serve(head=True)

        def do_GET(self):
            self.serve(head=False)

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        worker = Thread(target=lambda: server.serve_forever(poll_interval=0.05), daemon=True)
        worker.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}{path}"
        finally:
            server.shutdown()
            worker.join()
            block.cache_clear()
