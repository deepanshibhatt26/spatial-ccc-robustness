"""Amendment: add the ATAC-gated spatial smoothing condition (ATAC_SPA) to the CCC experiment.

Usage: PYTHONPATH=scripts python scripts/07b_add_atac_gated.py <label>

Reproduces EXACTLY the same thinned data as 07_run_ccc_experiment.py (same seeds, same LR
pairs, same spatial kernel, same metrics), so ATAC_SPA results are paired with the existing
36 runs. Safety check: the RAW condition is recomputed for the first run and must match the
stored RAW metrics from 07 (proves identical thinning/normalisation).
Output: results/ccc/<label>_metrics_atacspa.jsonl, results/ccc/<label>_global_atacspa.tsv
"""
import sys, os, json, time
import numpy as np
import pandas as pd
import anndata as ad
from scipy.stats import spearmanr
import ccc_lib as L

label = sys.argv[1]
SEEDS = [2022, 7, 42]
KEEPS = [0.8, 0.6, 0.4]
TOPK = 25
MET = f"results/ccc/{label}_metrics_atacspa.jsonl"
GLB = f"results/ccc/{label}_global_atacspa.tsv"
if os.path.exists(MET):
    os.remove(MET)

f0 = ad.read_h5ad(f"processed/{label}_fused_seed2022.h5ad")
xy = f0.obsm["spatial"].astype(float)
genes, counts, atac = f0.var_names, f0.X, f0.obsm["X_atac_lsi"]
C = L.spatial_connectivity(xy)
res_name = L.RESOURCE[label]
inter = L.fixed_interactions(f0.layers["lognorm"], genes, C, res_name)
inter_names = [f"{l}^{r}" for l, r in inter]
lr_genes = sorted({sub for p in inter for g in p for sub in g.split("_")})
gi = genes.get_indexer(lr_genes); assert (gi >= 0).all()

# frozen LR list must equal the one used in 07
g07 = pd.read_csv(f"results/ccc/{label}_global.tsv", sep="\t", index_col=0)
assert list(g07.index) == inter_names, "LR pair list differs from step 07"

W_gate = L.atac_gated_smoother(xy, atac)
W_spa = L.knn_smoother(xy)
overlap = np.mean([len(set(W_gate[i].indices) & set(W_spa[i].indices)) / L.K_SMOOTH for i in range(f0.n_obs)])
print(f"[{label}] spots {f0.n_obs}, LR pairs {len(inter)}; ATAC-gated vs spatial-kNN neighbour overlap {overlap:.3f}", flush=True)

def expr(lognorm, W=None):
    X = lognorm[:, gi].toarray()
    return X if W is None else np.asarray(W @ X)

def ccc(X):
    g, loc = L.run_bivariate(X, pd.Index(lr_genes), C, inter, res_name)
    return g.reindex(inter_names).values, loc[inter_names].values.astype(np.float32)

def metrics(g, loc, g_ref, loc_ref):
    rho = spearmanr(g, g_ref).correlation
    top = set(np.argsort(-g)[:TOPK]); top_r = set(np.argsort(-g_ref)[:TOPK])
    rs = []
    for j in range(loc.shape[1]):
        a, b = loc[:, j], loc_ref[:, j]; m = np.isfinite(a) & np.isfinite(b)
        if m.sum() > 10 and a[m].std() > 0 and b[m].std() > 0:
            rs.append(np.corrcoef(a[m], b[m])[0, 1])
    return dict(spearman_global=float(rho), jaccard_top25=len(top & top_r) / len(top | top_r),
                local_r_mean=float(np.mean(rs)), local_pairs_used=len(rs))

def write(row):
    with open(MET, "a") as fh: fh.write(json.dumps(row) + "\n")

lognorm0 = f0.layers["lognorm"]
ref_raw = ccc(expr(lognorm0))
ref_gate = ccc(expr(lognorm0, W_gate))
glob = {"1.0|-1|ATAC_SPA": ref_gate[0]}
write(dict(label=label, keep=1.0, rep=-1, seed=None, condition="ATAC_SPA", reference="RAWFULL",
           **metrics(*ref_gate, *ref_raw)))

stored = pd.read_json(f"results/ccc/{label}_metrics.jsonl", lines=True)
for keep in KEEPS:
    for r, s in enumerate(SEEDS):
        t1 = time.time()
        thin = L.thin_counts(counts, keep, seed=s + int(keep * 1000))
        lognorm, _ = L.rna_features(thin, genes, s)
        if keep == KEEPS[0] and r == 0:   # reproducibility check against step 07
            m_raw = metrics(*ccc(expr(lognorm)), *ref_raw)
            old = stored[(stored.keep == keep) & (stored.rep == r) & (stored.condition == "RAW")
                         & (stored.reference == "SELF")].iloc[0]
            for k_ in ["spearman_global", "jaccard_top25", "local_r_mean"]:
                assert abs(m_raw[k_] - old[k_]) < 1e-9, (k_, m_raw[k_], old[k_])
            print(f"[{label}] reproducibility check vs step 07: PASSED", flush=True)
        g, loc = ccc(expr(lognorm, W_gate))
        glob[f"{keep}|{r}|ATAC_SPA"] = g
        for refname, rr in [("SELF", ref_gate), ("RAWFULL", ref_raw)]:
            write(dict(label=label, keep=keep, rep=r, seed=s, condition="ATAC_SPA", reference=refname,
                       **metrics(g, loc, *rr)))
        print(f"[{label}] keep={keep} rep={r} done in {time.time()-t1:.0f}s", flush=True)

pd.DataFrame(glob, index=inter_names).to_csv(GLB, sep="\t")
print(f"[{label}] ALL DONE", flush=True)
