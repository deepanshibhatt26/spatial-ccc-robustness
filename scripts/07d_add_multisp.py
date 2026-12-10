"""Second fusion method: MultiSP (Cell Genomics 2026) in the CCC robustness experiment (MSP_FUSED).

Usage: PYTHONPATH=scripts python scripts/07d_add_multisp.py <label>
Identical to the FUSED condition of 07 (same thinning seeds, LR pairs, kernel, 15-NN smoothing in the
fused embedding, metrics) except the embedding comes from MultiSP (msp_lib.py) trained on the same
(thinned) RNA counts and the same exact ATAC LSI. Safety check: RAW metrics for the first run must
equal step 07. Output: results/ccc/<label>_metrics_msp.jsonl, results/ccc/<label>_global_msp.tsv
"""
import sys, os, json, time
import numpy as np
import pandas as pd
import anndata as ad
from scipy.stats import spearmanr
import ccc_lib as L
import msp_lib as M

label = sys.argv[1]
SEEDS = [2022, 7, 42]
KEEPS = [0.8, 0.6, 0.4]
TOPK = 25
COND = "MSP_FUSED"
MET = f"results/ccc/{label}_metrics_msp.jsonl"
GLB = f"results/ccc/{label}_global_msp.tsv"
done = set()
if os.path.exists(MET):
    for line in open(MET):
        d = json.loads(line); done.add((d["keep"], d["rep"], d["reference"]))

f0 = ad.read_h5ad(f"processed/{label}_fused_seed2022.h5ad")
xy = f0.obsm["spatial"].astype(float)
genes, counts, atac = f0.var_names, f0.X, f0.obsm["X_atac_lsi"]
C = L.spatial_connectivity(xy)
res_name = L.RESOURCE[label]
inter = L.fixed_interactions(f0.layers["lognorm"], genes, C, res_name)
inter_names = [f"{l}^{r}" for l, r in inter]
lr_genes = sorted({sub for p in inter for g in p for sub in g.split("_")})
gi = genes.get_indexer(lr_genes); assert (gi >= 0).all()
g07 = pd.read_csv(f"results/ccc/{label}_global.tsv", sep="\t", index_col=0)
assert list(g07.index) == inter_names, "LR pair list differs from step 07"
print(f"[{label}] spots {f0.n_obs}, LR pairs {len(inter)}", flush=True)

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

glob = {}
lognorm0, pcs0 = f0.layers["lognorm"], f0.obsm["X_rna_pca"]
ref_raw = ccc(expr(lognorm0))
ref, emb_full = {}, {}
t0 = time.time()
for s in SEEDS:
    emb_full[s] = M.multisp_embed(counts, genes, xy, atac, s)
    ref[s] = ccc(expr(lognorm0, L.knn_smoother(emb_full[s])))
    glob[f"1.0|{s}|{COND}"] = ref[s][0]
np.savez(f"processed/{label}_msp_full_emb.npz", **{str(s): emb_full[s] for s in SEEDS})
print(f"[{label}] full-data MultiSP fusions done in {time.time()-t0:.0f}s", flush=True)
for i, s in enumerate(SEEDS):
    if (1.0, i, "RAWFULL") not in done:
        write(dict(label=label, keep=1.0, rep=i, seed=s, condition=COND, reference="RAWFULL",
                   **metrics(*ref[s], *ref_raw)))
for i, j in [(0, 1), (0, 2), (1, 2)]:
    if (1.0, 10 * i + j, "OTHERSEED") not in done:
        write(dict(label=label, keep=1.0, rep=10 * i + j, seed=f"{SEEDS[i]}v{SEEDS[j]}", condition=COND,
                   reference="OTHERSEED", **metrics(*ref[SEEDS[i]], *ref[SEEDS[j]])))

stored = pd.read_json(f"results/ccc/{label}_metrics.jsonl", lines=True)
for keep in KEEPS:
    for r, s in enumerate(SEEDS):
        if all((keep, r, rf) in done for rf in ["SELF", "RAWFULL"]):
            continue
        t1 = time.time()
        thin = L.thin_counts(counts, keep, seed=s + int(keep * 1000))
        lognorm, pcs = L.rna_features(thin, genes, s)
        if keep == KEEPS[0] and r == 0:
            m_raw = metrics(*ccc(expr(lognorm)), *ref_raw)
            old = stored[(stored.keep == keep) & (stored.rep == r) & (stored.condition == "RAW")
                         & (stored.reference == "SELF")].iloc[0]
            for k_ in ["spearman_global", "jaccard_top25", "local_r_mean"]:
                assert abs(m_raw[k_] - old[k_]) < 1e-9, (k_, m_raw[k_], old[k_])
            print(f"[{label}] reproducibility check vs step 07: PASSED", flush=True)
        emb = M.multisp_embed(thin, genes, xy, atac, s)
        g, loc = ccc(expr(lognorm, L.knn_smoother(emb)))
        glob[f"{keep}|{r}|{COND}"] = g
        for refname, rr in [("SELF", ref[s]), ("RAWFULL", ref_raw)]:
            write(dict(label=label, keep=keep, rep=r, seed=s, condition=COND, reference=refname,
                       **metrics(g, loc, *rr)))
        print(f"[{label}] keep={keep} rep={r} done in {time.time()-t1:.0f}s", flush=True)

pd.DataFrame(glob, index=inter_names).to_csv(GLB, sep="\t")
print(f"[{label}] ALL DONE", flush=True)
