#!/usr/bin/env python3
"""
aggregate_results.py - turn results_long.csv into the paper's tables (LaTeX) + paired tests.

  python aggregate_results.py --results results --out results/tables.tex

Writes (all numbers come from the run; nothing is hard-coded):
  Table I   overall link prediction  (AUC, AP, Hits@10, MRR), mean +- std over seeds
  Table II  AUC-ROC by frequency bucket
  Table III Orphan Node Recovery Rate@K (rare bucket; moderate/common for reference)
  Table IV  paired bootstrap of rare-bucket AUC differences for the key contrasts
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ontokg_common import paired_bootstrap_auc_diff

LABEL = {
    "popularity": "Popularity (reference)", "jaccard": "Jaccard (flat)", "fastrp_flat": "FastRP (flat)", "fastrp_onto": "FastRP (+ontology)",
    "sage_flat": "GraphSAGE-style (flat)", "rgcn_flat": "R-GCN (flat)", "rgcn_onto": "R-GCN (ontology)",
    "rgcn_onto_rw": "R-GCN (ontology, reweighted)", "mf": "Non-neg. MF (flat)",
    "order_onto": "Order emb. (ontology)",
}
CONTRASTS = [  # (A, B, why)
    ("fastrp_onto", "fastrp_flat", "ontology effect, FastRP"),
    ("rgcn_onto", "rgcn_flat", "ontology effect, R-GCN"),
    ("rgcn_onto", "fastrp_onto", "model effect, ontology graph"),
    ("rgcn_onto_rw", "rgcn_onto", "reweighting effect"),
    ("rgcn_onto_rw", "fastrp_onto", "best R-GCN vs FastRP"),
    ("order_onto", "mf", "order loss effect"),
]


def ms(df, method, bucket, metric, fmt="{:.3f}"):
    v = df[(df.method == method) & (df.bucket == bucket) & (df.metric == metric)]["value"].dropna()
    if len(v) == 0:
        return "--"
    return (fmt + r" $\pm$ " + fmt).format(v.mean(), v.std(ddof=1) if len(v) > 1 else 0.0)


def table(df, methods, cols, caption, label, bucket_for=None):
    head = " & ".join(["Method"] + [c[0] for c in cols])
    lines = [r"\begin{table}[t]", r"\centering", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
             r"\footnotesize", r"\resizebox{\columnwidth}{!}{%", r"\begin{tabular}{l" + "c" * len(cols) + "}", r"\toprule",
             head + r" \\", r"\midrule"]
    for m in methods:
        if m not in df.method.unique():
            continue
        lines.append(" & ".join([LABEL.get(m, m)] + [ms(df, m, b, k) for _, b, k in cols]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}", ""]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default=None)
    ap.add_argument("--topk", type=int, default=10)
    ap.add_argument("--n-boot", type=int, default=1000)
    a = ap.parse_args()
    df = pd.read_csv(f"{a.results}/results_long.csv")
    methods = [m for m in LABEL if m in df.method.unique()]
    n_seeds = df.seed.nunique()
    out = []

    out.append(table(df, methods,
                     [("AUC-ROC", "overall", "auc"), ("AP", "overall", "ap"),
                      ("Hits@10", "overall", "hits@10"), ("MRR", "overall", "mrr")],
                     f"Overall link prediction (HAS\\_DIAGNOSIS), matched protocol; mean $\\pm$ std over "
                     f"{n_seeds} seeds. Jaccard is evaluated on a capped random subset of test pairs.",
                     "tab:overall"))
    out.append(table(df, methods,
                     [("Common", "common", "auc"), ("Moderate", "moderate", "auc"), ("Rare", "rare", "auc")],
                     "Link-prediction AUC-ROC by diagnosis-code frequency bucket "
                     "(common $\\geq$50, moderate 5--49, rare $<$5 admissions).", "tab:bucket"))
    out.append(table(df, [m for m in methods if m != "jaccard"],
                     [("Common", "common", "auc_matched"), ("Moderate", "moderate", "auc_matched"),
                      ("Rare", "rare", "auc_matched")],
                     "Link-prediction AUC-ROC by frequency bucket with \\emph{frequency-matched} negatives "
                     "(each negative is drawn from the same bucket as its positive), which removes popularity "
                     "bias from the bucket comparison.", "tab:bucket_matched"))
    out.append(table(df, [m for m in methods if m != "jaccard"],
                     [("Rare", "rare", f"orr@{a.topk}"), ("Moderate", "moderate", f"orr@{a.topk}"),
                      ("Common", "common", f"orr@{a.topk}")],
                     f"Orphan Node Recovery Rate@{a.topk} (\\%/100). Diagnosis-only candidates, cosine "
                     "similarity, ground truth = co-occurrence in held-out admissions.", "tab:orr"))

    out.append(table(df, [m for m in methods if m != "jaccard"],
                     [("Rare", "rare", f"orr_nc@{a.topk}"), ("Moderate", "moderate", f"orr_nc@{a.topk}")],
                     f"Popularity-adjusted Orphan Node Recovery Rate@{a.topk}: common codes are removed from "
                     "both the candidates and the ground truth. Compare with the popularity reference row.",
                     "tab:orr_nc"))

    # ---- paired bootstrap on rare bucket, per seed ------------------------------------------
    rows = []
    for A, B, why in CONTRASTS:
        if A not in methods or B not in methods:
            continue
        diffs, up, down = [], 0, 0
        for s in sorted(df.seed.unique()):
            fa, fb = f"{a.results}/scores_seed{s}_{A}.npz", f"{a.results}/scores_seed{s}_{B}.npz"
            if not (os.path.exists(fa) and os.path.exists(fb)):
                continue
            sa, sb = np.load(fa), np.load(fb)
            bk = np.load(f"{a.results}/split_seed{s}.npz", allow_pickle=True)["bucket"]
            ka = "neg_matched" if "neg_matched" in sa.files else "neg"
            d, lo, hi = paired_bootstrap_auc_diff(sa["pos"], sa[ka], sb["pos"], sb[ka],
                                                  bk == "rare", n_boot=a.n_boot, seed=s)
            diffs.append(d)
            up += int(lo > 0)
            down += int(hi < 0)
        if diffs:
            rows.append((f"{LABEL[A]} $-$ {LABEL[B]}", why,
                         f"{np.nanmean(diffs):+.3f}", f"{up}/{down}/{len(diffs) - up - down}"))
    if rows:
        out.append("\n".join([
            r"\begin{table}[t]", r"\centering",
            r"\caption{Paired bootstrap on rare-bucket AUC-ROC (frequency-matched negatives): mean difference over seeds; the last column counts seeds whose 95\% bootstrap interval lies above zero, "
            r"below zero, or contains zero (the direction matters: a mixed count means no reliable effect).}", r"\label{tab:paired}", r"\footnotesize", r"\resizebox{\columnwidth}{!}{%",
            r"\begin{tabular}{llcc}", r"\toprule", r"Contrast & Effect & $\Delta$AUC & Seeds $\uparrow$/$\downarrow$/n.s. \\",
            r"\midrule"] + [" & ".join(r) + r" \\" for r in rows] +
            [r"\bottomrule", r"\end{tabular}}", r"\end{table}", ""]))

    txt = "\n".join(out)
    if a.out:
        open(a.out, "w").write(txt)
        print("wrote", a.out)
    print(txt)


if __name__ == "__main__":
    main()
