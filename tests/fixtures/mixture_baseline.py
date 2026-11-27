"""Archived mixture kernel using binned frequencies."""
import os
import zlib
import numpy as np

base = os.environ["N13_BASE"]
R4W = f"{base}/round4/work"
with np.load(f"{base}/ref/human_cs/panel_sites.npz") as panel:
    AF = panel["af"].astype(np.float64)
    KEY = panel["key"]
chrom = KEY >> 29
pos = KEY & ((1 << 29) - 1)
BLOCK = np.unique(chrom * 1000 + pos // 10_000_000, return_inverse=True)[1].astype(np.int32)
DCAP = 20
H = np.array([0.0, 0.1, 0.5, 0.9, 1.0])
E = np.geomspace(3e-5, 0.05, 30)
F = np.r_[np.linspace(0, 0.1, 41), np.linspace(0.1, 1, 91)[1:]]
NBOOT = 300
PBINS = 100
PI = np.array([0.0])
MASKTAG = ""
_MASK = {}


def ref_mask(ref, variant="main"):
    """strict homozygous sites of a reference: (sorted idx, genotype 0/2). variant 'main' or 'nohela' (noisy-site panel
    built without the HeLa reference)."""
    k = (ref, variant)
    if k not in _MASK:
        z = np.load(f"{R4W}/refmask_{variant}{MASKTAG}.npz")
        _MASK[k] = (z[f"idx|{ref}"].astype(np.int64), z[f"g|{ref}"].astype(np.int8))
    return _MASK[k]


def site_table(idx, r, a, ref, seed_key, variant="main"):
    """foreign-allele counts at the claimed reference's strict homozygous sites covered by the run"""
    midx, mg = ref_mask(ref, variant)
    order = np.argsort(idx, kind="stable"); idx, r, a = idx[order], r[order], a[order]
    com, ir, im = np.intersect1d(idx, midx, assume_unique=False, return_indices=True)
    rr, aa, g = r[ir], a[ir], mg[im]
    n = rr + aa; k = np.where(g == 0, aa, rr); pf = np.where(g == 0, AF[com], 1 - AF[com])
    keep = n >= 1
    n, k, pf, com = n[keep], k[keep], pf[keep], com[keep]
    over = n > DCAP
    if over.any():
        rng = np.random.default_rng(zlib.crc32(seed_key.encode()))
        k[over] = rng.hypergeometric(k[over], n[over] - k[over], DCAP); n[over] = DCAP
    return {"n": n, "k": k, "pf": pf, "block": BLOCK[com], "idx": com}


def _ll_unique(un, uk, upf):
    """log P(k | n, pf; pi, e, f) for unique (n, k, pf-bin) rows over the (PI, E, F) grid -> (U, len(PI) * len(E) * len(F))"""
    q = E[None, :, None] + F[None, None, :] * H[:, None, None] * (1 - 2 * E[None, :, None])       # (5, nE, nF)
    q = np.clip(q, 1e-12, 1 - 1e-12); lq = np.log(q); l1q = np.log1p(-q)
    het = 2 * upf * (1 - upf)
    w = np.stack([(1 - upf) ** 2, 0.2 * het, 0.6 * het, 0.2 * het, upf ** 2], 1)                    # (U, 5)
    lw = np.log(np.maximum(w, 1e-300))
    nf, kf = un.astype(float), uk.astype(float)
    lh = np.stack([kf * np.log(x) + (nf - kf) * np.log1p(-x) for x in (0.5, 0.1, 0.9)], 1) + np.log([0.6, 0.2, 0.2])
    llhet = lh.max(1) + np.log(np.exp(lh - lh.max(1)[:, None]).sum(1))                              # (U,)
    out = np.empty((len(un), len(PI), len(E) * len(F)))
    for s in range(0, len(un), 400):
        n = nf[s:s + 400, None, None, None]; k = kf[s:s + 400, None, None, None]
        t = k * lq[None] + (n - k) * l1q[None] + lw[s:s + 400, :, None, None]                       # (u, 5, nE, nF)
        m = t.max(1)
        llm = (m + np.log(np.exp(t - m[:, None]).sum(1))).reshape(len(n), -1)                      # (u, nE*nF)
        for j, pi in enumerate(PI):
            if pi == 0: out[s:s + 400, j] = llm
            else: out[s:s + 400, j] = np.logaddexp(np.log1p(-pi) + llm, np.log(pi) + llhet[s:s + 400, None])
    return out.reshape(len(un), -1)


def block_ll(T):
    """per-block log-likelihood over the grid: (used blocks, len(E) * len(F))"""
    pb = np.clip(np.round(T["pf"] * PBINS).astype(np.int64), 0, PBINS)
    code = (T["n"] * (DCAP + 1) + T["k"]) * (PBINS + 1) + pb
    u, inv = np.unique(code, return_inverse=True)
    un = u // (PBINS + 1) // (DCAP + 1); uk = (u // (PBINS + 1)) % (DCAP + 1); upf = (u % (PBINS + 1)) / PBINS
    LL = _ll_unique(un, uk, upf)
    ub, binv = np.unique(T["block"], return_inverse=True)
    C = np.zeros((len(ub), len(u)))
    np.add.at(C, (binv, inv), 1.0)
    return C @ LL


def fit(T, seed_key, nboot=NBOOT):
    """f point estimate, profile-likelihood statistics and block-bootstrap interval"""
    o = {"n_sites": int(len(T["n"])), "depth_sum": int(T["n"].sum()), "foreign_sum": int(T["k"].sum()),
         "n_blocks": int(len(np.unique(T["block"]))) if len(T["n"]) else 0}
    if len(T["n"]) == 0:
        o.update({"f_hat": np.nan, "f_lo": np.nan, "f_hi": np.nan, "e_hat": np.nan, "lrt0": np.nan, "lrt1": np.nan}); return o
    BL = block_ll(T); nP, nE, nF = len(PI), len(E), len(F)
    tot = BL.sum(0).reshape(nP * nE, nF); prof = tot.max(0); fi = int(np.argmax(prof))
    pe = int(np.argmax(tot[:, fi]))
    o["f_hat"] = float(F[fi]); o["e_hat"] = float(E[pe % nE]); o["pi_hat"] = float(PI[pe // nE])
    o["lrt0"] = float(2 * (prof[fi] - prof[0])); o["lrt1"] = float(2 * (prof[fi] - prof[-1]))
    nb = BL.shape[0]
    rng = np.random.default_rng(zlib.crc32(("boot|" + seed_key).encode()))
    W = rng.multinomial(nb, np.full(nb, 1.0 / nb), size=nboot).astype(float)
    bs = F[np.argmax((W @ BL).reshape(nboot, nP * nE, nF).max(1), 1)]
    o["f_lo"] = float(np.percentile(bs, 2.5)); o["f_hi"] = float(np.percentile(bs, 97.5))
    return o
