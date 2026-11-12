"""WP20 probe (runs on the box): list each Phase 4 candidate source, download a
small sample onto the SSD (publisher checksums checked by fetch.download), and
print file structure only: mat keys/shapes/dtypes, CSV headers, archive member
lists. It never prints label statistics and never scores anything, so it does not
break notes/33 §3 ("fold rules from documentation only"). Big zip archives are
listed by HTTP range reads of their central directory, without downloading them.

Usage: python scripts/analysis/p4_probe.py [name ...]   (default: all)
Output: ~/work/scratch/probe/<name>/ and outputs/p4/probe/<name>.txt
"""
from __future__ import annotations

import io
import json
import re
import sys
import urllib.request
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "remote" / "datasets"))
import fetch  # noqa: E402

SCRATCH = Path.home() / "work" / "scratch" / "probe"
OUT = REPO / "outputs" / "p4" / "probe"

# name -> (sources, how many files to sample: int, or "all"; sample filter regex)
CANDIDATES: dict[str, tuple[list[dict], object, str]] = {
    "jnu": ([{"kind": "github_tree", "repo": "ClarkGableWang/JNU-Bearing-Dataset", "ref": "main", "include": "."}], "all", "."),
    "dlr": ([{"kind": "mendeley", "dataset": "chwhh9n3bf", "version": 2, "include": "."}], 4, "."),
    "pla": ([{"kind": "mendeley", "dataset": "yrms2v89p7", "version": 1, "include": "."}], 3, "."),
    "sqv": ([{"kind": "github_tree", "repo": "shenliuuu/SQ-dataset-with-variable-speed-for-fault-diagnosis", "ref": "main", "include": "."}], 3, r"\.txt$"),
    "sdust": ([{"kind": "github_tree", "repo": "JRWang-SDUST/SDUST-Dataset", "ref": "main", "include": "."}], 3, r"\.mat$"),
    "hust_hz": ([{"kind": "github_tree", "repo": "CHAOZHAO-1/HUSTbearing-dataset", "ref": "main", "include": "."}], "all", r"\.(md|txt)$"),
    "uos_a": ([{"kind": "mendeley", "dataset": "53vtnjy6c6", "version": 1, "include": "."}], 3, "."),
    "uos_b": ([{"kind": "mendeley", "dataset": "7trwzz77xh", "version": 1, "include": "."}], 3, "."),
    "uos_c": ([{"kind": "mendeley", "dataset": "2cygy6y4rk", "version": 2, "include": "."}], 3, "."),
    "unsw": ([{"kind": "hf_tree", "repo": "alidi/bearing-run2failure-unsw", "include": "."},
              {"kind": "mendeley", "dataset": "h4df4mgrfb", "version": 3, "include": "."}], 2, r"\.(md|txt|json|pdf)$"),
    "dirg": ([{"kind": "zenodo", "record": 3559553, "include": "."}], 0, "^$"),
    "saarland": ([{"kind": "zenodo", "record": 15376389, "include": "."}, {"kind": "zenodo", "record": 11108502, "include": "."}], 0, "^$"),
    "upm_a": ([{"kind": "zenodo", "record": 3898941, "include": "."}], 0, "^$"),
    "upm_b": ([{"kind": "zenodo", "record": 5084404, "include": "."}], 0, "^$"),
    "upm_c": ([{"kind": "zenodo", "record": 8241763, "include": "."}], 0, "^$"),
    "mafaulda": ([{"kind": "url", "files": [
        {"name": "normal.zip", "url": "https://www02.smt.ufrj.br/~offshore/mfs/database/mafaulda/normal.zip"},
        {"name": "underhang.zip", "url": "https://www02.smt.ufrj.br/~offshore/mfs/database/mafaulda/underhang.zip"},
        {"name": "overhang.zip", "url": "https://www02.smt.ufrj.br/~offshore/mfs/database/mafaulda/overhang.zip"}]}], 0, "^$"),
}

UA = {"User-Agent": "Mozilla/5.0 (research data fetch)"}


class HttpRange(io.RawIOBase):
    """Seekable read-only file over HTTP range requests (for zip central directories)."""

    def __init__(self, url: str):
        self.url, self.pos = url, 0
        req = urllib.request.Request(url, method="HEAD", headers=UA)
        with urllib.request.urlopen(req, timeout=60) as r:
            self.size = int(r.headers["Content-Length"])
            self.final = r.geturl()

    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos

    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]
        return self.pos

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        if n == 0 or self.pos >= self.size:
            return b""
        end = min(self.size, self.pos + n) - 1
        req = urllib.request.Request(self.final, headers={**UA, "Range": f"bytes={self.pos}-{end}"})
        with urllib.request.urlopen(req, timeout=120) as r:
            data = r.read()
        self.pos += len(data)
        return data

    def readinto(self, b):
        d = self.read(len(b)); b[:len(d)] = d
        return len(d)


def describe_array_file(p: Path) -> list[str]:
    out = []
    suf = p.suffix.lower()
    try:
        if suf == ".mat":
            try:
                import scipy.io as sio
                m = sio.loadmat(p, squeeze_me=False)
                for k, v in m.items():
                    if k.startswith("__"):
                        continue
                    out.append(f"    {k}: {getattr(v, 'shape', '?')} {getattr(v, 'dtype', type(v).__name__)}")
                    if getattr(v, "dtype", None) is not None and v.dtype.names:
                        for f in v.dtype.names:
                            sub = v[f].ravel()[0] if v[f].size else None
                            out.append(f"      .{f}: {getattr(sub, 'shape', '?')} {getattr(sub, 'dtype', type(sub).__name__)}"
                                       + (f" = {sub.ravel()[:3]}" if getattr(sub, 'size', 99) <= 3 else ""))
                    elif getattr(v, "size", 99) <= 4:
                        out.append(f"      = {v.ravel()}")
            except NotImplementedError:
                import h5py
                with h5py.File(p, "r") as h:
                    h.visititems(lambda n, o: out.append(f"    {n}: {getattr(o, 'shape', '')} {getattr(o, 'dtype', '')}"))
        elif suf in (".csv", ".txt", ".tsv", ".dat"):
            with open(p, "r", errors="replace") as f:
                head = [next(f, "").rstrip()[:200] for _ in range(6)]
            n = sum(1 for _ in open(p, "rb"))
            out += [f"    lines={n}"] + [f"    | {h}" for h in head]
        elif suf in (".md", ".json"):
            out += ["    " + line[:200] for line in p.read_text(errors="replace").splitlines()[:80]]
        elif suf == ".npy":
            import numpy as np
            a = np.load(p, mmap_mode="r")
            out.append(f"    {a.shape} {a.dtype}")
        elif suf == ".zip":
            with zipfile.ZipFile(p) as z:
                names = z.namelist()
            out.append(f"    zip members={len(names)}")
            out += [f"    - {n}" for n in names[:40]]
    except Exception as exc:  # noqa: BLE001
        out.append(f"    (could not read: {exc!r})")
    return out


def probe(name: str) -> str:
    sources, nsample, filt = CANDIDATES[name]
    lines = [f"== {name}"]
    for src in sources:
        try:
            specs = fetch.RESOLVERS[src["kind"]](src)
        except Exception as exc:  # noqa: BLE001
            lines.append(f"  source {src} -> FAILED {exc!r}")
            continue
        tot = sum(s.size or 0 for s in specs)
        lines.append(f"  source {src['kind']} {src.get('repo') or src.get('dataset') or src.get('record') or ''}: "
                     f"{len(specs)} files, {tot / 1e9:.2f} GB")
        exts: dict[str, int] = {}
        for s in specs:
            e = Path(s.name).suffix.lower() or "(none)"
            exts[e] = exts.get(e, 0) + 1
        lines.append(f"  extensions: {exts}")
        for s in specs[:60]:
            lines.append(f"   {s.size or 0:>13,d}  {s.name}")
        if len(specs) > 60:
            lines.append(f"   ... {len(specs) - 60} more; last: {specs[-1].name}")
        # zip archives: list members by range read
        for s in specs:
            if s.name.lower().endswith(".zip") and (s.size or 1e9) > 50e6:
                try:
                    url = fetch.direct_url(s.url)
                    with zipfile.ZipFile(HttpRange(url)) as z:
                        infos = z.infolist()
                        lines.append(f"  [{s.name}] {len(infos)} members")
                        for i in infos[:50]:
                            lines.append(f"     {i.file_size:>12,d}  {i.filename}")
                        if len(infos) > 50:
                            lines.append(f"     ... last: {infos[-1].filename}")
                        # sample the smallest data-looking members
                        data = [i for i in infos if re.search(r"\.(mat|csv|txt|tdms|npy|xlsx)$", i.filename, re.I)]
                        data.sort(key=lambda i: i.file_size)
                        for i in data[:1] + data[len(data) // 2: len(data) // 2 + 1]:
                            if i.file_size > 300e6:
                                continue
                            dest = SCRATCH / name / "zipsample" / Path(i.filename).name
                            dest.parent.mkdir(parents=True, exist_ok=True)
                            dest.write_bytes(z.read(i))
                            lines.append(f"   sample member {i.filename}:")
                            lines += describe_array_file(dest)
                except Exception as exc:  # noqa: BLE001
                    lines.append(f"  [{s.name}] range listing failed: {exc!r}")
        # downloads
        pat = re.compile(filt)
        pick = [s for s in specs if pat.search(s.name)]
        if nsample != "all":
            if pick and nsample:
                step = max(1, len(pick) // int(nsample))
                pick = pick[::step][: int(nsample)]
            else:
                pick = []
        for s in pick:
            if (s.size or 0) > 1.5e9:
                lines.append(f"   skip download (big): {s.name}")
                continue
            dest = SCRATCH / name / fetch.safe_relname(s.name)
            try:
                if not dest.exists():
                    fetch.download(s, dest)
                lines.append(f"   sample {s.name}:")
                lines += describe_array_file(dest)
            except Exception as exc:  # noqa: BLE001
                lines.append(f"   download {s.name} failed: {exc!r}")
        break  # first source that resolves is enough
    return "\n".join(lines)


def main() -> None:
    names = sys.argv[1:] or list(CANDIDATES)
    OUT.mkdir(parents=True, exist_ok=True)
    for n in names:
        txt = probe(n)
        (OUT / f"{n}.txt").write_text(txt + "\n")
        print(txt, flush=True)


if __name__ == "__main__":
    main()
