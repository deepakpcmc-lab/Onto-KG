"""
ontokg_common.py  -  data, splits, baselines and metrics for OntoKG-Med (matched protocol).

Pure numpy/scipy/sklearn (no torch).  Everything that is compared in the paper
(FastRP, Jaccard, R-GCN, order embeddings) uses the SAME:
  * node universe          (Admission, Diagnosis, [ICDCategory, ICDBlock, DiseaseCategory])
  * train/val/test split   (build_splits, one per seed)
  * test positives and negatives (fixed per seed, filtered against ALL true edges)
  * frequency buckets      (computed once from admission counts per code)
Only the *graph given to the model* differs: flat (no IS_A edges) vs ontology (with IS_A edges).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.metrics import average_precision_score, roc_auc_score

BUCKETS = {"common": (50, 10**9), "moderate": (5, 49), "rare": (1, 4)}


# ----------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------
def load_graph(diagnoses_icd_csv, hierarchy_csv, max_admissions=None, seed=0):
    """Build index maps and edge arrays from MIMIC-IV hosp/diagnoses_icd + our hierarchy CSV.

    Returns dict with:
      n_adm, n_dx, adm_dx (E,2)  [admission_idx, dx_idx]  deduplicated,
      dx_key list, isa_dx_cat (Dx->Cat), isa_cat_blk, isa_blk_chp  (index pairs),
      n_cat, n_blk, n_chp
    Diagnoses not present in the hierarchy file are dropped (and counted).
    """
    dx = pd.read_csv(diagnoses_icd_csv, usecols=["hadm_id", "icd_code", "icd_version"],
                     dtype={"icd_code": str})
    dx["icd_code"] = dx["icd_code"].str.strip()
    dx["dx_key"] = dx["icd_version"].astype(str) + ":" + dx["icd_code"]
    h = pd.read_csv(hierarchy_csv, dtype={"icd_code": str, "chapter": str})
    keep = dx["dx_key"].isin(set(h["dx_key"]))
    dropped = int((~keep).sum())
    dx = dx[keep].drop_duplicates(["hadm_id", "dx_key"])

    if max_admissions:
        rng = np.random.default_rng(seed)
        adm_ids = dx["hadm_id"].unique()
        pick = rng.choice(adm_ids, size=min(max_admissions, len(adm_ids)), replace=False)
        dx = dx[dx["hadm_id"].isin(set(pick))]

    adm_codes, adm_idx = np.unique(dx["hadm_id"].values, return_inverse=True)
    dx_keys, dx_idx = np.unique(dx["dx_key"].values, return_inverse=True)
    h = h.drop_duplicates("dx_key").set_index("dx_key").loc[dx_keys]  # aligned to dx_idx

    cats, cat_of_dx = np.unique(h["category"].values, return_inverse=True)
    blk_of_cat = h.groupby("category")["block"].first().loc[cats].values
    blks, blk_of_cat_idx = np.unique(blk_of_cat, return_inverse=True)
    chp_of_blk = h.groupby("block")["chapter"].first().loc[blks].values
    chps, chp_of_blk_idx = np.unique(chp_of_blk, return_inverse=True)

    return dict(
        n_adm=len(adm_codes), n_dx=len(dx_keys),
        n_cat=len(cats), n_blk=len(blks), n_chp=len(chps),
        adm_dx=np.stack([adm_idx, dx_idx], 1).astype(np.int64),
        dx_keys=dx_keys, adm_ids=adm_codes,
        isa_dx_cat=np.stack([np.arange(len(dx_keys)), cat_of_dx], 1).astype(np.int64),
        isa_cat_blk=np.stack([np.arange(len(cats)), blk_of_cat_idx], 1).astype(np.int64),
        isa_blk_chp=np.stack([np.arange(len(blks)), chp_of_blk_idx], 1).astype(np.int64),
        dropped_rows_not_in_hierarchy=dropped,
    )


# ----------------------------------------------------------------------------
# Frequency buckets and splits
# ----------------------------------------------------------------------------
def code_counts(adm_dx, n_dx):
    return np.bincount(adm_dx[:, 1], minlength=n_dx)


def bucket_of(counts):
    """bucket name per diagnosis node, based on admission count over the whole analysis graph."""
    out = np.empty(len(counts), dtype=object)
    for name, (lo, hi) in BUCKETS.items():
        out[(counts >= lo) & (counts <= hi)] = name
    return out


def build_splits(adm_dx, n_dx, seed, frac=(0.7, 0.1, 0.2), min_train_per_code=1):
    """Random edge split 70/10/20 with a guarantee that every code keeps >= min_train_per_code
    training edges (codes with a single admission are train-only: they cannot be evaluated).
    Returns train, val, test index arrays into adm_dx.
    """
    rng = np.random.default_rng(seed)
    E = len(adm_dx)
    order = rng.permutation(E)
    split = np.zeros(E, dtype=np.int8)               # 0 train, 1 val, 2 test
    r = rng.random(E)
    split[r >= frac[0]] = 1
    split[r >= frac[0] + frac[1]] = 2
    # enforce min train edges per code
    n_train = np.bincount(adm_dx[split == 0, 1], minlength=n_dx)
    need = np.where(n_train < min_train_per_code)[0]
    if len(need):
        need_set = np.zeros(n_dx, dtype=bool)
        need_set[need] = True
        cand = np.where(need_set[adm_dx[:, 1]] & (split != 0))[0]
        # promote edges one at a time, in random order, until each code has enough
        cand = cand[rng.permutation(len(cand))]
        have = n_train.copy()
        for e in cand:
            c = adm_dx[e, 1]
            if have[c] < min_train_per_code:
                split[e] = 0
                have[c] += 1
    return np.where(split == 0)[0], np.where(split == 1)[0], np.where(split == 2)[0]


def sample_negatives(pos_edges, all_edges_set_csr, n_dx, rng, n_neg=1):
    """Corrupt the diagnosis of each positive uniformly; reject true edges (any split)."""
    adm = np.repeat(pos_edges[:, 0], n_neg)
    out = np.empty(len(adm), dtype=np.int64)
    todo = np.arange(len(adm))
    while len(todo):
        cand = rng.integers(0, n_dx, size=len(todo))
        bad = np.asarray(all_edges_set_csr[adm[todo], cand]).ravel() > 0
        out[todo[~bad]] = cand[~bad]
        todo = todo[bad]
    return np.stack([adm, out], 1)


def sample_negatives_matched(pos_edges, T, bucket_per_dx, rng, max_rounds=30):
    """One negative per positive, drawn uniformly from the SAME frequency bucket as the positive's
    diagnosis and filtered against all true edges. Used for bucket-level AUC: with uniform negatives
    a rare positive is compared with a typically more popular code, so the metric mostly measures
    popularity bias instead of admission-specific relevance."""
    out = np.empty(len(pos_edges), dtype=np.int64)
    pos_bucket = bucket_per_dx[pos_edges[:, 1]]
    for b in BUCKETS:
        pool = np.where(bucket_per_dx == b)[0]
        todo = np.where(pos_bucket == b)[0]
        if len(todo) == 0 or len(pool) == 0:
            continue
        for _ in range(max_rounds):
            cand = rng.choice(pool, size=len(todo))
            bad = np.asarray(T[pos_edges[todo, 0], cand]).ravel() > 0
            out[todo[~bad]] = cand[~bad]
            todo = todo[bad]
            if len(todo) == 0:
                break
        if len(todo):                       # pathological: keep last draw
            out[todo] = rng.choice(pool, size=len(todo))
    return np.stack([pos_edges[:, 0], out], 1)


def true_edge_matrix(adm_dx, n_adm, n_dx):
    return sp.csr_matrix((np.ones(len(adm_dx), dtype=np.int8), (adm_dx[:, 0], adm_dx[:, 1])),
                         shape=(n_adm, n_dx))


# ----------------------------------------------------------------------------
# Adjacency for baselines
# ----------------------------------------------------------------------------
def build_adjacency(G, train_edges, ontology: bool):
    """Symmetric adjacency over ALL nodes (adm | dx | cat | blk | chp), train edges only.
    ontology=False -> flat graph (no IS_A); ontology=True -> adds the three IS_A levels."""
    n_adm, n_dx, n_cat, n_blk, n_chp = (G[k] for k in ("n_adm", "n_dx", "n_cat", "n_blk", "n_chp"))
    off_dx = n_adm
    off_cat = off_dx + n_dx
    off_blk = off_cat + n_cat
    off_chp = off_blk + n_blk
    N = off_chp + n_chp
    rows, cols = [train_edges[:, 0]], [train_edges[:, 1] + off_dx]
    if ontology:
        rows += [G["isa_dx_cat"][:, 0] + off_dx, G["isa_cat_blk"][:, 0] + off_cat,
                 G["isa_blk_chp"][:, 0] + off_blk]
        cols += [G["isa_dx_cat"][:, 1] + off_cat, G["isa_cat_blk"][:, 1] + off_blk,
                 G["isa_blk_chp"][:, 1] + off_chp]
    r, c = np.concatenate(rows), np.concatenate(cols)
    A = sp.coo_matrix((np.ones(len(r), dtype=np.float32), (r, c)), shape=(N, N)).tocsr()
    A = ((A + A.T) > 0).astype(np.float32)
    return A, dict(adm=0, dx=off_dx, cat=off_cat, blk=off_blk, chp=off_chp, N=N)


# ----------------------------------------------------------------------------
# Baselines
# ----------------------------------------------------------------------------
def fastrp(A, dim=128, iter_weights=(0.0, 1.0, 1.0, 1.0), seed=0, norm_power=-0.5):
    """FastRP (Chen et al. 2019): sparse random projection, normalised powers of A.
    Isolated nodes get an all-zero embedding (by construction)."""
    rng = np.random.default_rng(seed)
    N = A.shape[0]
    deg = np.asarray(A.sum(1)).ravel()
    s = 3.0                                              # very sparse projection (Achlioptas)
    R = rng.choice([-1.0, 0.0, 1.0], size=(N, dim),
                   p=[1 / (2 * s), 1 - 1 / s, 1 / (2 * s)]).astype(np.float32) * np.sqrt(s)
    with np.errstate(divide="ignore"):
        dnorm = np.where(deg > 0, np.power(np.maximum(deg, 1.0), norm_power), 0.0)
    R = R * dnorm[:, None]
    Dinv = sp.diags(np.where(deg > 0, 1.0 / np.maximum(deg, 1.0), 0.0).astype(np.float32))
    P = Dinv @ A
    cur, out = R, np.zeros_like(R)
    for w in iter_weights:
        cur = P @ cur
        if w:
            n = np.linalg.norm(cur, axis=1, keepdims=True)
            out += w * cur / np.maximum(n, 1e-12)
    return out.astype(np.float32)


def jaccard_scores(train_edges, n_adm, n_dx, pairs):
    """Co-diagnosis Jaccard for (admission, diagnosis) pairs, flat graph, train edges only.
    score(a, d) = mean over the admission's OTHER train diagnoses c of
                  |N(d) & N(c)| / |N(d) | N(c)|,   N(.) = set of train admissions of a code.
    (Plain neighbourhood Jaccard is undefined between an admission and a diagnosis because the
    graph is bipartite, so the 2-hop variant is used.)  Cost grows with code frequency, so the
    caller may evaluate on a capped random subset of pairs."""
    B = sp.csr_matrix((np.ones(len(train_edges), dtype=np.int8),
                       (train_edges[:, 0], train_edges[:, 1])), shape=(n_adm, n_dx))
    BT = B.T.tocsr()
    BT.sort_indices()
    B.sort_indices()
    cache = {}

    def nbrs(c):
        if c not in cache:
            cache[c] = BT.indices[BT.indptr[c]:BT.indptr[c + 1]]
        return cache[c]

    sc = np.zeros(len(pairs), dtype=np.float32)
    for i, (a, d) in enumerate(pairs):
        codes = B.indices[B.indptr[a]:B.indptr[a + 1]]
        codes = codes[codes != d]
        nd = nbrs(d)
        if len(codes) == 0 or len(nd) == 0:
            continue
        v = np.empty(len(codes), dtype=np.float32)
        for j, c in enumerate(codes):
            nc = nbrs(c)
            inter = np.intersect1d(nd, nc, assume_unique=True).size
            v[j] = inter / (len(nd) + len(nc) - inter)
        sc[i] = v.mean()
    return sc


# ----------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------
def link_metrics(pos_scores, neg_scores, pos_dx, bucket_per_dx, hits_negs=None):
    """AUC-ROC and AP overall and per bucket, from one positive and one negative per edge.
    Bucket is the bucket of the POSITIVE diagnosis; its paired negative is assigned to the
    same bucket so each bucket's AUC is computed over matched positive/negative pairs."""
    res = {}
    y = np.r_[np.ones(len(pos_scores)), np.zeros(len(neg_scores))]
    s = np.r_[pos_scores, neg_scores]
    res["overall"] = dict(auc=roc_auc_score(y, s), ap=average_precision_score(y, s), n=len(pos_scores))
    b = bucket_per_dx[pos_dx]
    for name in BUCKETS:
        m = b == name
        if m.sum() < 2:
            res[name] = dict(auc=np.nan, ap=np.nan, n=int(m.sum()))
            continue
        yy = np.r_[np.ones(m.sum()), np.zeros(m.sum())]
        ss = np.r_[pos_scores[m], neg_scores[m]]
        res[name] = dict(auc=roc_auc_score(yy, ss), ap=average_precision_score(yy, ss), n=int(m.sum()))
    return res


def hits_mrr(pos_scores, neg_matrix_scores, ks=(10,)):
    """pos_scores (n,), neg_matrix_scores (n, m): sampled ranking of each positive against m
    negatives (ties broken pessimistically).  Replaces the old 'Precision@10'."""
    rank = 1 + (neg_matrix_scores >= pos_scores[:, None]).sum(1)
    out = {"mrr": float(np.mean(1.0 / rank))}
    for k in ks:
        out[f"hits@{k}"] = float(np.mean(rank <= k))
    return out


def orphan_recovery_rate(emb_dx, G_adm_dx, test_edges, train_edges, bucket_per_dx, n_dx, K=10,
                         target_bucket="rare", metric="cosine", rank_scores=None, exclude_bucket=None):
    """Orphan Node Recovery Rate@K  (pre-registered definition).

    Population  : diagnosis codes in `target_bucket` that have >= 1 held-out (test) admission.
    Candidates  : Diagnosis nodes ONLY (never admissions/hubs), excluding the code itself.
    Similarity  : cosine on `emb_dx`.
    Recovered   : at least one of the code's top-K most similar diagnosis codes is among the
                  OTHER diagnoses recorded for at least one of its held-out admissions
                  (ground truth = real co-occurrence in held-out data, independent of the ICD
                  hierarchy, so ontology-aware and flat methods are judged identically).
    Codes with an all-zero embedding (isolated in the model's graph) count as NOT recovered.
    exclude_bucket='common' gives the popularity-adjusted variant (ORR-nc): common codes are removed from
    BOTH the candidates and the ground truth, because very frequent codes co-occur with almost every
    admission and a method that always proposes them already scores high (see the 'popularity' reference).
    Returns (rate, n_population).
    """
    if rank_scores is None:
        E = np.asarray(emb_dx, dtype=np.float32)
        nrm = np.linalg.norm(E, axis=1)
        En = E / np.maximum(nrm[:, None], 1e-12)
    else:                                   # reference: same global ranking for every code
        rank_scores = np.asarray(rank_scores, dtype=np.float64)
    # co-diagnoses of every admission = all diagnoses of that admission (train + val + test)
    all_e = G_adm_dx
    adm_to_dx = {}
    order = np.argsort(all_e[:, 0], kind="stable")
    a_sorted, d_sorted = all_e[order, 0], all_e[order, 1]
    bounds = np.r_[0, np.where(np.diff(a_sorted))[0] + 1, len(a_sorted)]
    for i in range(len(bounds) - 1):
        adm_to_dx[a_sorted[bounds[i]]] = d_sorted[bounds[i]:bounds[i + 1]]

    excl = (bucket_per_dx == exclude_bucket) if exclude_bucket else np.zeros(n_dx, dtype=bool)

    test_by_dx = {}
    for a, d in test_edges:
        if bucket_per_dx[d] == target_bucket:
            test_by_dx.setdefault(d, []).append(a)
    pop = sorted(test_by_dx)
    if not pop:
        return float("nan"), 0
    hits = 0
    for d in pop:
        if rank_scores is None:
            if nrm[d] < 1e-12:
                continue
            sims = En @ En[d]
            sims[d] = -np.inf
            sims[nrm < 1e-12] = -np.inf
        else:
            sims = rank_scores.copy()
            sims[d] = -np.inf
        sims[excl] = -np.inf               # popularity-adjusted variant: common codes are not candidates
        top = np.argpartition(-sims, K)[:K]
        truth = set()
        for a in test_by_dx[d]:
            truth.update(int(x) for x in adm_to_dx[a] if x != d and not excl[x])
        if truth.intersection(int(t) for t in top):
            hits += 1
    return hits / len(pop), len(pop)


def paired_bootstrap_auc_diff(pos_a, neg_a, pos_b, neg_b, mask, n_boot=1000, seed=0):
    """Paired bootstrap of AUC(A) - AUC(B) over matched (positive, negative) test pairs in `mask`.
    Returns (mean_diff, ci_low, ci_high)."""
    rng = np.random.default_rng(seed)
    idx = np.where(mask)[0]
    if len(idx) < 10:
        return float("nan"), float("nan"), float("nan")
    diffs = np.empty(n_boot)
    for b in range(n_boot):
        s = rng.choice(idx, size=len(idx), replace=True)
        ya = np.r_[np.ones(len(s)), np.zeros(len(s))]
        diffs[b] = (roc_auc_score(ya, np.r_[pos_a[s], neg_a[s]])
                    - roc_auc_score(ya, np.r_[pos_b[s], neg_b[s]]))
    return float(diffs.mean()), float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))
