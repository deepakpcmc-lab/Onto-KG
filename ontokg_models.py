"""
ontokg_models.py - torch models for OntoKG-Med.

Requires torch>=2.1 (only for the learned models; FastRP, Jaccard and the popularity reference need no torch).

Models
  rgcn   : relation-weighted R-GCN (basis decomposition), DistMult decoder.
           graph = flat      -> relations HAS_DX, HAS_DX^-1
           graph = ontology  -> + IS_A, IS_A^-1   (Dx->Cat->Blk->Chp)
  sage   : GraphSAGE-style control = same code with ALL relations collapsed into ONE
           (shared weight, mean aggregation) on the flat graph.
  order  : shallow non-negative order embeddings (Vendrov et al.) + BCE link loss;
           lambda_order = 0 gives the matrix-factorisation control.

Rare-code reweighting: every training positive (and the negatives drawn for it) is weighted by
w(code) = count(code)^(-alpha), normalised to mean 1 over training positives. alpha = 0 is the
original unweighted objective.
"""
from __future__ import annotations

import copy
import time

import numpy as np
import scipy.sparse as sp


def _torch():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    return torch, nn, F


# ----------------------------------------------------------------------------
# Relation matrices
# ----------------------------------------------------------------------------
def node_offsets(G):
    off_dx = G["n_adm"]
    off_cat = off_dx + G["n_dx"]
    off_blk = off_cat + G["n_cat"]
    off_chp = off_blk + G["n_blk"]
    return dict(adm=0, dx=off_dx, cat=off_cat, blk=off_blk, chp=off_chp, N=off_chp + G["n_chp"])


def _row_norm(M):
    deg = np.asarray(M.sum(1)).ravel()
    inv = np.where(deg > 0, 1.0 / np.maximum(deg, 1.0), 0.0).astype(np.float32)
    return sp.diags(inv) @ M


def build_rel_mats(G, train_edges, ontology: bool):
    """Row-normalised relation matrices (N x N); row i aggregates messages INTO node i.
    c_{i,r} = |N_i^r| as in Eq. (1)."""
    off = node_offsets(G)
    N = off["N"]

    def mat(rows, cols):
        return sp.coo_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(N, N)).tocsr()

    a, d = train_edges[:, 0], train_edges[:, 1] + off["dx"]
    rels = [mat(a, d),            # HAS_DIAGNOSIS^-1 : admission <- its diagnoses
            mat(d, a)]            # HAS_DIAGNOSIS    : diagnosis <- its admissions
    if ontology:
        ch = np.concatenate([G["isa_dx_cat"][:, 0] + off["dx"], G["isa_cat_blk"][:, 0] + off["cat"],
                             G["isa_blk_chp"][:, 0] + off["blk"]])
        pa = np.concatenate([G["isa_dx_cat"][:, 1] + off["cat"], G["isa_cat_blk"][:, 1] + off["blk"],
                             G["isa_blk_chp"][:, 1] + off["chp"]])
        rels += [mat(pa, ch),     # IS_A   : parent <- children
                 mat(ch, pa)]     # IS_A^-1: child  <- parent
    return rels


def build_single_mat(G, train_edges, ontology):
    rels = build_rel_mats(G, train_edges, ontology)
    tot = rels[0]
    for m in rels[1:]:
        tot = tot + m
    return [_row_norm((tot > 0).astype(np.float32))]


def mats_for(G, train_edges, ontology, single):
    if single:
        return build_single_mat(G, train_edges, ontology)
    return [_row_norm(m) for m in build_rel_mats(G, train_edges, ontology)]


def to_torch_sparse(mats, device):
    torch, _, _ = _torch()
    out = []
    for M in mats:
        M = M.tocoo()
        idx = torch.from_numpy(np.vstack([M.row, M.col]).astype(np.int64))
        val = torch.from_numpy(M.data.astype(np.float32))
        out.append(torch.sparse_coo_tensor(idx, val, M.shape).coalesce().to(device))
    return out


# ----------------------------------------------------------------------------
# R-GCN
# ----------------------------------------------------------------------------
def make_rgcn(N, n_rel, dim, layers, bases, dropout):
    torch, nn, F = _torch()

    class RGCN(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(N, dim)
            nn.init.xavier_uniform_(self.emb.weight)
            self.V = nn.ParameterList([nn.Parameter(torch.empty(bases, dim, dim)) for _ in range(layers)])
            self.A = nn.ParameterList([nn.Parameter(torch.empty(n_rel, bases)) for _ in range(layers)])
            self.W0 = nn.ModuleList([nn.Linear(dim, dim, bias=False) for _ in range(layers)])
            for v in self.V:
                nn.init.xavier_uniform_(v)
            for a in self.A:
                nn.init.xavier_uniform_(a)
            self.rel = nn.Parameter(torch.ones(dim))          # DistMult relation vector
            self.layers, self.drop = layers, dropout

        def encode(self, mats):
            h = self.emb.weight
            for l in range(self.layers):
                HV = torch.einsum("nd,bde->bne", h, self.V[l])          # (B, N, d)
                out = self.W0[l](h)
                for r, M in enumerate(mats):
                    comb = torch.einsum("b,bne->ne", self.A[l][r], HV)
                    out = out + torch.sparse.mm(M, comb)
                h = F.dropout(F.relu(out), self.drop, self.training) if l < self.layers - 1 else out
            return h

        def score(self, h, a, d):
            return (h[a] * self.rel * h[d]).sum(-1)

    return RGCN()


# ----------------------------------------------------------------------------
# Order embeddings (+ link loss)
# ----------------------------------------------------------------------------
def make_order(N, dim):
    torch, nn, F = _torch()

    class Order(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(N, dim)
            nn.init.normal_(self.emb.weight, 0.0, 0.1)
            self.b = nn.Parameter(torch.zeros(1))

        def vec(self, idx):
            return F.softplus(self.emb(idx))

        def link(self, a, d):
            return (self.vec(a) * self.vec(d)).sum(-1) + self.b

        def violation(self, child, parent):
            # Vendrov convention: child IS_A parent  <=>  child >= parent coordinate-wise.
            return (F.relu(self.vec(parent) - self.vec(child)) ** 2).sum(-1)

        def all_vec(self):
            return F.softplus(self.emb.weight)

    return Order()


# ----------------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------------
def code_weights(counts, train_dx, alpha):
    w = np.power(np.maximum(counts, 1).astype(np.float64), -alpha)
    w = w / w[train_dx].mean()
    return w.astype(np.float32)


def train_graph_model(G, tr_edges, val_pos, val_neg, counts, *, ontology, single, seed, dim=64,
                      layers=2, bases=4, steps=300, batch=50000, n_neg=5, lr=5e-3, alpha=0.0,
                      folds=5, eval_every=25, device="cpu", dropout=0.1, patience=6, log=print):
    """Train an R-GCN (or single-relation SAGE-style) model. Returns embedding matrix over all
    nodes (numpy) and a score(pairs) closure. Leakage-free: supervision edges of a step are
    removed from the message-passing graph of that step; at evaluation the message graph is ALL
    training edges and nothing else (no val/test edges)."""
    torch, nn, F = _torch()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    off = node_offsets(G)
    fold_id = rng.integers(0, folds, len(tr_edges))
    mats_fold = [to_torch_sparse(mats_for(G, tr_edges[fold_id != f], ontology, single), device)
                 for f in range(folds)]
    mats_full = to_torch_sparse(mats_for(G, tr_edges, ontology, single), device)
    n_rel = len(mats_full)
    model = make_rgcn(off["N"], n_rel, dim, layers, bases, dropout).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    w_all = torch.from_numpy(code_weights(counts, tr_edges[:, 1], alpha)).to(device)

    def val_auc():
        from sklearn.metrics import roc_auc_score
        model.eval()
        with torch.no_grad():
            h = model.encode(mats_full)
            ps = model.score(h, torch.from_numpy(val_pos[:, 0]).to(device),
                             torch.from_numpy(val_pos[:, 1] + off["dx"]).to(device)).cpu().numpy()
            ns = model.score(h, torch.from_numpy(val_neg[:, 0]).to(device),
                             torch.from_numpy(val_neg[:, 1] + off["dx"]).to(device)).cpu().numpy()
        model.train()
        return roc_auc_score(np.r_[np.ones(len(ps)), np.zeros(len(ns))], np.r_[ps, ns])

    best, best_state, bad = -1.0, None, 0
    t_enc = t_loss = t_bwd = 0.0
    model.train()
    for step in range(steps):
        f = step % folds
        sup = tr_edges[fold_id == f]
        sel = sup[rng.integers(0, len(sup), min(batch, len(sup) * 2))]
        neg_dx = rng.integers(0, G["n_dx"], (len(sel), n_neg))     # uniform => rare codes get negatives too
        _t0 = time.perf_counter()
        h = model.encode(mats_fold[f])
        _t1 = time.perf_counter()
        a = torch.from_numpy(sel[:, 0]).to(device)
        dpos = torch.from_numpy(sel[:, 1] + off["dx"]).to(device)
        dneg = torch.from_numpy(neg_dx.ravel() + off["dx"]).to(device)
        sp_ = model.score(h, a, dpos)
        sn_ = model.score(h, a.repeat_interleave(n_neg), dneg)
        w = w_all[torch.from_numpy(sel[:, 1]).to(device)]
        loss = (F.binary_cross_entropy_with_logits(sp_, torch.ones_like(sp_), reduction="none") * w).mean() \
            + (F.binary_cross_entropy_with_logits(sn_, torch.zeros_like(sn_), reduction="none")
               * w.repeat_interleave(n_neg)).mean()
        _t2 = time.perf_counter()
        opt.zero_grad()
        loss.backward()
        opt.step()
        _t3 = time.perf_counter()
        t_enc += _t1 - _t0
        t_loss += _t2 - _t1
        t_bwd += _t3 - _t2
        if (step + 1) % eval_every == 0 or step == steps - 1:
            auc = val_auc()
            log(f"    step {step+1:4d} loss {loss.item():.4f} val-AUC {auc:.4f}"
                f"  [since last log: encode {t_enc:.0f}s, score+loss {t_loss:.0f}s, backward {t_bwd:.0f}s]")
            t_enc = t_loss = t_bwd = 0.0
            if auc > best:
                best, bad = auc, 0
                best_state = copy.deepcopy(model.state_dict())
            else:
                bad += 1
                if bad >= patience:
                    break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        H = model.encode(mats_full)
        rel = model.rel.detach().cpu().numpy()
    H = H.cpu().numpy()

    def score(pairs):
        return (H[pairs[:, 0]] * rel * H[pairs[:, 1] + off["dx"]]).sum(1)

    return H[off["dx"]:off["dx"] + G["n_dx"]], score, dict(best_val_auc=float(best))


def train_order(G, tr_edges, val_pos, val_neg, counts, *, ontology, seed, dim=64, steps=1500,
                batch=100000, n_neg=5, lr=5e-2, alpha=0.0, lambda_order=1.0, margin=1.0,
                eval_every=100, device="cpu", patience=6, log=print):
    """Order embeddings + BCE link loss on the SAME non-negative vectors.
    lambda_order = 0 (or ontology=False) -> plain matrix-factorisation control."""
    torch, nn, F = _torch()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    off = node_offsets(G)
    model = make_order(off["N"], dim).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    w_all = torch.from_numpy(code_weights(counts, tr_edges[:, 1], alpha)).to(device)
    use_isa = ontology and lambda_order > 0
    if use_isa:
        child = np.concatenate([G["isa_dx_cat"][:, 0] + off["dx"], G["isa_cat_blk"][:, 0] + off["cat"],
                                G["isa_blk_chp"][:, 0] + off["blk"]])
        parent = np.concatenate([G["isa_dx_cat"][:, 1] + off["cat"], G["isa_cat_blk"][:, 1] + off["blk"],
                                 G["isa_blk_chp"][:, 1] + off["chp"]])
        level_hi = np.concatenate([np.full(len(G["isa_dx_cat"]), off["cat"]),
                                   np.full(len(G["isa_cat_blk"]), off["blk"]),
                                   np.full(len(G["isa_blk_chp"]), off["chp"])])
        level_n = np.concatenate([np.full(len(G["isa_dx_cat"]), G["n_cat"]),
                                  np.full(len(G["isa_cat_blk"]), G["n_blk"]),
                                  np.full(len(G["isa_blk_chp"]), G["n_chp"])])

    def val_auc():
        from sklearn.metrics import roc_auc_score
        model.eval()
        with torch.no_grad():
            ps = model.link(torch.from_numpy(val_pos[:, 0]).to(device),
                            torch.from_numpy(val_pos[:, 1] + off["dx"]).to(device)).cpu().numpy()
            ns = model.link(torch.from_numpy(val_neg[:, 0]).to(device),
                            torch.from_numpy(val_neg[:, 1] + off["dx"]).to(device)).cpu().numpy()
        model.train()
        return roc_auc_score(np.r_[np.ones(len(ps)), np.zeros(len(ns))], np.r_[ps, ns])

    best, best_state, bad = -1.0, None, 0
    for step in range(steps):
        sel = tr_edges[rng.integers(0, len(tr_edges), batch)]
        neg_dx = rng.integers(0, G["n_dx"], (len(sel), n_neg))
        a = torch.from_numpy(sel[:, 0]).to(device)
        dpos = torch.from_numpy(sel[:, 1] + off["dx"]).to(device)
        dneg = torch.from_numpy(neg_dx.ravel() + off["dx"]).to(device)
        w = w_all[torch.from_numpy(sel[:, 1]).to(device)]
        lp, ln = model.link(a, dpos), model.link(a.repeat_interleave(n_neg), dneg)
        loss = (F.binary_cross_entropy_with_logits(lp, torch.ones_like(lp), reduction="none") * w).mean() \
            + (F.binary_cross_entropy_with_logits(ln, torch.zeros_like(ln), reduction="none")
               * w.repeat_interleave(n_neg)).mean()
        if use_isa:
            i = rng.integers(0, len(child), batch)
            c = torch.from_numpy(child[i]).to(device)
            p = torch.from_numpy(parent[i]).to(device)
            # negative parent: random node at the same level
            p_neg = torch.from_numpy(level_hi[i] + rng.integers(0, level_n[i])).to(device)
            pos_v = model.violation(c, p)
            neg_v = F.relu(margin - model.violation(c, p_neg))
            loss = loss + lambda_order * (pos_v.mean() + neg_v.mean())
        opt.zero_grad()
        loss.backward()
        opt.step()
        if (step + 1) % eval_every == 0 or step == steps - 1:
            auc = val_auc()
            log(f"    step {step+1:4d} loss {loss.item():.4f} val-AUC {auc:.4f}")
            if auc > best:
                best, bad = auc, 0
                best_state = copy.deepcopy(model.state_dict())
            else:
                bad += 1
                if bad >= patience:
                    break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        V = model.all_vec().cpu().numpy()
        b = float(model.b.item())

    def score(pairs):
        return (V[pairs[:, 0]] * V[pairs[:, 1] + off["dx"]]).sum(1) + b

    return V[off["dx"]:off["dx"] + G["n_dx"]], score, dict(best_val_auc=float(best))
