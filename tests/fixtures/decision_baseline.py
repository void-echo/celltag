"""Archived run-level decision rules."""
import os
import pandas as pd

work = f'{os.environ["N13_BASE"]}/round3/work'
thresholds = pd.read_csv(f"{work}/hs_thresholds.tsv", sep="\t").iloc[0]
TN, TP, MS = thresholds.tau_neg, thresholds.tau_pos, int(thresholds.min_sites)
groups = pd.read_csv(f"{work}/hsref_groups.tsv", sep="\t").set_index("ref_cvcl")
USABLE = set(groups.index[groups.ref_ok == 1])
GOF = groups.group.to_dict()
NM = groups.ref_name.to_dict()
PS = 0.2


def read_stats(acc, dirs):
    for d in dirs:
        p = f"{d}/{acc}.stats"
        if os.path.exists(p):
            out = {}
            for line in open(p):
                if "=" in line:
                    k, v = line.rstrip("\n").split("=", 1); out.setdefault(k, v)
            return out
    return {}


def call_runs(R, S, dirs, claims_by_bp):
    """R: runs (acc, bp, claim[, label]); S: scores (acc, n_cov, llr|ref, n|ref); dirs: genotype dirs with .stats.
    Returns R with call (total-LLR rule), call_ps (per-site rule), identity, points_in_study."""
    refs = [c.split("|")[1] for c in S.columns if c.startswith("llr|") and c.split("|")[1] in USABLE]
    st = pd.DataFrame([{"acc": a, "pipe_status": read_stats(a, dirs).get("status", "")} for a in R.acc])
    X = R.merge(st, on="acc", how="left").merge(S, on="acc", how="left")
    rows = []
    for _, r in X.iterrows():
        o = {"acc": r.acc}
        if not str(r.pipe_status).startswith("ok") or pd.isna(r.get("n_cov")):
            o["call"] = o["call_ps"] = "no_data"; rows.append(o); continue
        c = r.claim
        if c not in USABLE:
            o["call"] = o["call_ps"] = "no_reference"; rows.append(o); continue
        n = r[f"n|{c}"]; l = r[f"llr|{c}"]
        sc = {q: (r[f"llr|{q}"] if r[f"n|{q}"] >= MS else -1e18) for q in refs}
        b = max(sc, key=sc.get); oth = {q: v for q, v in sc.items() if GOF[q] != GOF[c]}; b2 = max(oth, key=oth.get)
        ps = l / max(n, 1)
        o.update({"n_claimed": int(n), "llr_claimed": float(l), "llr_claimed_per_site": float(ps), "best": NM[b], "llr_best": float(sc[b]),
                  "best_other": NM[b2], "llr_best_other": float(oth[b2]), "best_is_claimed_group": int(GOF[b] == GOF[c])})
        ident = NM[b2] if oth[b2] >= TP else "not_in_reference_set"; ident_ref = b2 if oth[b2] >= TP else ""
        if n < MS: o["call"] = o["call_ps"] = "undeterminable"
        else:
            o["call"] = "consistent" if l >= TP else ("rejected" if l <= TN else "grey")
            o["call_ps"] = "consistent" if ps >= PS else ("rejected" if ps <= -PS else "weak")
            if o["call"] == "rejected" or o["call_ps"] == "rejected":
                o["identity"] = ident; o["identity_ref"] = ident_ref
        rows.append(o)
    C = pd.DataFrame(rows)
    X = X[[c for c in X.columns if not (c.startswith("llr|") or c.startswith("n|"))]].merge(C, on="acc", how="left")
    X["identity_ref"] = X.get("identity_ref", pd.Series([""] * len(X))).fillna("")
    X["points_in_study"] = [int(i != "" and i in (claims_by_bp.get(bp, set()) - {c})) for i, bp, c in zip(X.identity_ref, X.bp, X.claim)]
    return X
