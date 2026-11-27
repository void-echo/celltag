"""Archived identity kernel used as an independent regression baseline."""
import os
import numpy as np
import pandas as pd

base = os.environ["N13_BASE"]
work = f"{base}/round3/work"
EPS = 0.01
DCAP = 10
CLIP = 5.0
with np.load(f"{base}/ref/human_cs/panel_sites.npz") as panel:
    AF = panel["af"].astype(np.float64)
RS = pd.read_csv(f"{work}/hs_refset.tsv", sep="\t")
G = np.load(f"{work}/hsref_G.npy", mmap_mode="r")


def counts(path):
    z = np.load(path)
    return z["idx"].astype(np.int64), z["r"].astype(np.int64), z["a"].astype(np.int64)


def site_ll(r, a):
    d = r + a
    s = np.where(d > DCAP, DCAP / np.maximum(d, 1), 1.0)
    r2 = np.round(r * s); a2 = np.round(a * s); d2 = r2 + a2
    l1e, le = np.log(1 - EPS), np.log(EPS)
    ll0 = r2 * l1e + a2 * le; ll2 = r2 * le + a2 * l1e
    ll1 = np.log(0.6 * 0.5 ** d2 + 0.2 * 0.9 ** r2 * 0.1 ** a2 + 0.2 * 0.1 ** r2 * 0.9 ** a2)
    return np.stack([ll0, ll1, ll2])


def null_ll(L, af):
    p = af; w = np.stack([(1 - p) ** 2, 2 * p * (1 - p), p ** 2])
    m = L.max(0)
    return m + np.log((w * np.exp(L - m)).sum(0))


def score_one(path):
    idx, r, a = counts(path)
    keep = (r + a) >= 1
    idx, r, a = idx[keep], r[keep], a[keep]
    L = site_ll(r, a); ln = null_ll(L, AF[idx])
    g = np.asarray(G[:, idx])                                    # refs x sites
    out_llr = np.zeros(len(RS)); out_n = np.zeros(len(RS), int)
    for gi in (0, 1, 2):
        m = g == gi
        v = np.clip(L[gi] - ln, -CLIP, CLIP)
        out_llr += (m * v[None, :]).sum(1); out_n += m.sum(1)
    return out_llr, out_n, int(len(idx))
