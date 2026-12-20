#!/usr/bin/env python3
"""
run_experiments.py - OntoKG-Med matched-protocol benchmark.

Example (smoke test, ~minutes):
  python run_experiments.py --diagnoses-icd hosp/diagnoses_icd.csv.gz  # or .csv \
      --hierarchy out_csv/diagnosis_hierarchy.csv --out results_smoke \
      --max-admissions 20000 --seeds 1 --steps 60 --device cpu

Example (full):
  python run_experiments.py --diagnoses-icd hosp/diagnoses_icd.csv.gz  # or .csv \
      --hierarchy out_csv/diagnosis_hierarchy.csv --out results --seeds 5 \
      --steps 300 --device cuda --alpha 0.5

Methods (all share node universe, splits, test positives/negatives, buckets):
  jaccard      flat   co-diagnosis Jaccard (capped subset of test pairs)
  fastrp_flat  flat   FastRP
  fastrp_onto  onto   FastRP on the graph WITH IS_A edges   <- separates 'ontology' from 'model'
  sage_flat    flat   GraphSAGE-style single-relation mean aggregator
  rgcn_flat    flat   R-GCN without IS_A edges               <- separates 'model' from 'ontology'
  rgcn_onto    onto   R-GCN (ontology-aware), unweighted loss
  rgcn_onto_rw onto   R-GCN (ontology-aware), rare-code reweighted loss (--alpha)
  mf           flat   non-negative matrix factorisation control (order loss off)
  order_onto   onto   order embeddings + link loss
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ontokg_common import (BUCKETS, bucket_of, build_adjacency, build_splits, code_counts, fastrp,
                           hits_mrr, jaccard_scores, link_metrics, load_graph,
                           orphan_recovery_rate, sample_negatives, sample_negatives_matched,
                           true_edge_matrix)

ALL_METHODS = ["popularity", "jaccard", "fastrp_flat", "fastrp_onto", "sage_flat", "rgcn_flat", "rgcn_onto",
               "rgcn_onto_rw", "mf", "order_onto"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--diagnoses-icd", required=True)
    ap.add_argument("--hierarchy", required=True)
    ap.add_argument("--out", default="results")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--max-admissions", type=int, default=None,
                    help="random subsample of admissions (bucket counts are recomputed on the sample)")
    ap.add_argument("--methods", default=",".join(ALL_METHODS))
    ap.add_argument("--dim", type=int, default=64)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--alpha", type=float, default=0.5, help="rare-code reweighting exponent")
    ap.add_argument("--lambda-order", type=float, default=1.0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch", type=int, default=50000, help="supervision edges per step (R-GCN)")
    ap.add_argument("--n-neg", type=int, default=5, help="negatives per positive (R-GCN)")
    ap.add_argument("--eval-every", type=int, default=25)
    ap.add_argument("--order-steps", type=int, default=None,
                    help="steps for mf / order_onto (default: 5 x --steps); their validation AUC rises slowly")
    ap.add_argument("--threads", type=int, default=None, help="torch CPU threads (default: torch decides)")
    ap.add_argument("--seed-start", type=int, default=0,
                    help="first seed; results of other seeds already in --out are kept (run seeds one by one)")
    ap.add_argument("--topk", type=int, default=10)
    ap.add_argument("--jaccard-max-pairs", type=int, default=50000)
    ap.add_argument("--rank-max-edges", type=int, default=20000,
                    help="max test edges used for Hits@10/MRR (99 sampled negatives each)")
    args = ap.parse_args()
    methods = [m for m in args.methods.split(",") if m]
    os.makedirs(args.out, exist_ok=True)

    t0 = time.time()
    G = load_graph(args.diagnoses_icd, args.hierarchy, args.max_admissions, seed=0)
    counts = code_counts(G["adm_dx"], G["n_dx"])
    bucket = bucket_of(counts)
    summary = dict(n_adm=G["n_adm"], n_dx=G["n_dx"], n_edges=len(G["adm_dx"]), n_cat=G["n_cat"],
                   n_blk=G["n_blk"], n_chp=G["n_chp"],
                   dropped_rows_not_in_hierarchy=G["dropped_rows_not_in_hierarchy"],
                   codes_per_bucket={k: int((bucket == k).sum()) for k in BUCKETS},
                   singleton_codes=int((counts == 1).sum()))
    print(json.dumps(summary, indent=1))
    json.dump(summary, open(f"{args.out}/graph_summary.json", "w"), indent=1)

    T = true_edge_matrix(G["adm_dx"], G["n_adm"], G["n_dx"])
    rows = []
    res_csv = f"{args.out}/results_long.csv"
    new_seeds = set(range(args.seed_start, args.seed_start + args.seeds))
    if os.path.exists(res_csv):          # resume/append: keep earlier seeds/methods, replace only the (seed, method) pairs rerun now
        old = pd.read_csv(res_csv)
        rows = old[~(old.seed.isin(new_seeds) & old.method.isin(methods))].to_dict("records")
    if args.threads:
        try:
            import torch
            torch.set_num_threads(args.threads)
        except ImportError:
            pass

    def record(seed, method, res, rank, orr, extra=None, suffix="", orr_nc=None):
        for b, d in res.items():
            rows.append(dict(seed=seed, method=method, bucket=b, metric="auc" + suffix, value=d["auc"], n=d["n"]))
            rows.append(dict(seed=seed, method=method, bucket=b, metric="ap" + suffix, value=d["ap"], n=d["n"]))
        for b, d in (rank or {}).items():
            for k, v in d.items():
                rows.append(dict(seed=seed, method=method, bucket=b, metric=k, value=v, n=d.get("n", np.nan)))
        for b, (rate, n) in (orr or {}).items():
            rows.append(dict(seed=seed, method=method, bucket=b, metric=f"orr@{args.topk}", value=rate, n=n))
        for b, (rate, n) in (orr_nc or {}).items():
            rows.append(dict(seed=seed, method=method, bucket=b, metric=f"orr_nc@{args.topk}", value=rate, n=n))
        for k, v in (extra or {}).items():
            rows.append(dict(seed=seed, method=method, bucket="-", metric=k, value=v, n=np.nan))

    for seed in sorted(new_seeds):
        print(f"\n=== seed {seed} ({time.time()-t0:.0f}s) ===")
        rng = np.random.default_rng(1000 + seed)
        tr, va, te = build_splits(G["adm_dx"], G["n_dx"], seed)
        tr_e, va_e, te_e = G["adm_dx"][tr], G["adm_dx"][va], G["adm_dx"][te]
        # validation negatives are frequency-matched so early stopping / model selection does not
        # reward popularity learning (uniform negatives favour models that just rank common codes first)
        va_neg = sample_negatives_matched(va_e, T, bucket, rng)
        te_neg = sample_negatives(te_e, T, G["n_dx"], rng)
        te_neg_m = sample_negatives_matched(te_e, T, bucket, rng)   # same-bucket negatives
        # ranking set: 99 negatives for a fixed subset of test edges
        rk = rng.permutation(len(te_e))[: args.rank_max_edges]
        rk_pos = te_e[rk]
        rk_neg = sample_negatives(rk_pos, T, G["n_dx"], rng, n_neg=99)
        bucket_te = bucket[te_e[:, 1]]
        bucket_rk = bucket[rk_pos[:, 1]]
        np.savez_compressed(f"{args.out}/split_seed{seed}.npz", test_pos=te_e, test_neg=te_neg,
                            bucket=bucket_te)

        def evaluate(name, score_fn, emb_dx, rank_scores=None):
            def score(p, bs=200000):        # chunked: avoids multi-GB temporaries on large pair sets
                return np.concatenate([score_fn(p[i:i + bs]) for i in range(0, len(p), bs)])
            sp_, sn_, sn_m = score(te_e), score(te_neg), score(te_neg_m)
            res = link_metrics(sp_, sn_, te_e[:, 1], bucket)
            res_m = link_metrics(sp_, sn_m, te_e[:, 1], bucket)
            res_m.pop("overall")
            rp = score(rk_pos)
            rn = score(rk_neg).reshape(len(rk_pos), 99)
            h_all = hits_mrr(rp, rn)
            rank = {"overall": {"hits@10": h_all["hits@10"], "mrr": h_all["mrr"]}}
            for b in BUCKETS:
                m = bucket_rk == b
                if m.sum() >= 5:
                    h = hits_mrr(rp[m], rn[m])
                    rank[b] = {"hits@10": h["hits@10"], "mrr": h["mrr"]}
            orr, orr_nc = {}, {}
            if emb_dx is not None or rank_scores is not None:
                for b in ("rare", "moderate"):
                    orr_nc[b] = orphan_recovery_rate(emb_dx, G["adm_dx"], te_e, tr_e, bucket, G["n_dx"],
                                                     K=args.topk, target_bucket=b, rank_scores=rank_scores,
                                                     exclude_bucket="common")
                for b in BUCKETS:
                    orr[b] = orphan_recovery_rate(emb_dx, G["adm_dx"], te_e, tr_e, bucket, G["n_dx"],
                                                  K=args.topk, target_bucket=b, rank_scores=rank_scores)
            record(seed, name, res, rank, orr, orr_nc=orr_nc)
            record(seed, name, res_m, None, None, suffix="_matched")
            np.savez_compressed(f"{args.out}/scores_seed{seed}_{name}.npz", pos=sp_, neg=sn_, neg_matched=sn_m)
            r = res
            print(f"  {name:13s} AUC all {r['overall']['auc']:.3f} | common {r['common']['auc']:.3f} "
                  f"mod {r['moderate']['auc']:.3f} rare {r['rare']['auc']:.3f} | matched-neg: "
                  f"common {res_m['common']['auc']:.3f} mod {res_m['moderate']['auc']:.3f} rare {res_m['rare']['auc']:.3f} | "
                  f"ORR@{args.topk}(rare) {orr.get('rare', (float('nan'), 0))[0]:.3f} "
                  f"ORR-nc(rare) {orr_nc.get('rare', (float('nan'), 0))[0]:.3f}")

        # ---- classical baselines ------------------------------------------------------------
        if "popularity" in methods:          # sanity reference: log training frequency of the code
            pop = np.log1p(np.bincount(tr_e[:, 1], minlength=G["n_dx"])).astype(np.float32)
            evaluate("popularity", lambda p, pop=pop: pop[p[:, 1]], None, rank_scores=pop)
        if "jaccard" in methods:
            k = min(args.jaccard_max_pairs, len(te_e))
            sub = rng.permutation(len(te_e))[:k]
            sp_ = jaccard_scores(tr_e, G["n_adm"], G["n_dx"], te_e[sub])
            sn_ = jaccard_scores(tr_e, G["n_adm"], G["n_dx"], te_neg[sub])
            res = link_metrics(sp_, sn_, te_e[sub, 1], bucket)
            record(seed, "jaccard", res, None, None, extra=dict(n_pairs_evaluated=k))
            print(f"  jaccard       AUC all {res['overall']['auc']:.3f} (subset of {k} test pairs)")

        for name, onto in (("fastrp_flat", False), ("fastrp_onto", True)):
            if name in methods:
                A, off = build_adjacency(G, tr_e, ontology=onto)
                Z = fastrp(A, dim=128, seed=seed)
                score = lambda p, Z=Z, off=off: (Z[p[:, 0]] * Z[p[:, 1] + off["dx"]]).sum(1)
                evaluate(name, score, Z[off["dx"]:off["cat"]])

        # ---- learned models (torch) ----------------------------------------------------------
        graph_models = [("sage_flat", False, True, 0.0), ("rgcn_flat", False, False, 0.0),
                        ("rgcn_onto", True, False, 0.0), ("rgcn_onto_rw", True, False, args.alpha)]
        if any(m in methods for m, *_ in graph_models):
            from ontokg_models import train_graph_model
            for name, onto, single, alpha in graph_models:
                if name not in methods:
                    continue
                print(f"  training {name} ...")
                emb, score, info = train_graph_model(
                    G, tr_e, va_e, va_neg, counts, ontology=onto, single=single, seed=seed,
                    dim=args.dim, steps=args.steps, alpha=alpha, device=args.device,
                    batch=args.batch, n_neg=args.n_neg, eval_every=args.eval_every)
                evaluate(name, score, emb)

        order_models = [("mf", False, 0.0), ("order_onto", True, args.lambda_order)]
        if any(m in methods for m, *_ in order_models):
            from ontokg_models import train_order
            for name, onto, lam in order_models:
                if name not in methods:
                    continue
                print(f"  training {name} ...")
                emb, score, info = train_order(
                    G, tr_e, va_e, va_neg, counts, ontology=onto, seed=seed, dim=args.dim,
                    steps=args.order_steps or max(args.steps * 5, 300), lambda_order=lam,
                    device=args.device)
                evaluate(name, score, emb)

        pd.DataFrame(rows).to_csv(res_csv, index=False)

    print(f"\nDone in {time.time()-t0:.0f}s -> {args.out}/results_long.csv")


if __name__ == "__main__":
    main()
