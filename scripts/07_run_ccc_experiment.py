"""Step 3: CCC robustness experiment for one section (resumable).

Usage: PYTHONPATH=scripts python scripts/07_run_ccc_experiment.py <label>

Design (fixed before running):
  Conditions (expression used for LIANA+ bivariate CCC):
    RAW      log-normalised RNA, no smoothing
    RNA_KNN  RNA averaged over 15 nearest spots in RNA-PCA space
    SPA_KNN  RNA averaged over 15 nearest spots in physical space   (control)
    ATAC_KNN RNA averaged over 15 nearest spots in ATAC-LSI space
    FUSED    RNA averaged over 15 nearest spots in SpatialGlue space
  Perturbation: binomial thinning of RNA counts, keep 0.8/0.6/0.4, 3 replicates.
    Each replicate r uses seed SEEDS[r] for thinning, PCA and SpatialGlue.
    RNA embedding and SpatialGlue are recomputed on the thinned RNA; ATAC is unchanged.
  LR pairs: frozen per section = pairs with ligand and receptor in >=5% spots in RAW full data.
  Spatial kernel: Gaussian, bandwidth = median nearest-spot distance, cutoff 0.1.
  References: (a) SELF = same condition on full data (FUSED: same seed);
              (b) RAWFULL = RAW on full data.
  Metrics vs each reference: Spearman of global Moran's R over LR pairs; Jaccard of top-25
  pairs; mean Pearson r of local cosine scores across spots (all pairs).
Outputs: results/ccc/<label>_metrics.jsonl, results/ccc/<label>_global.tsv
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
os.makedirs("results/ccc", exist_ok=True)
MET = f"results/ccc/{label}_metrics.jsonl"
GLB = f"results/ccc/{label}_global.tsv"
done = set()
if os.path.exists(MET):
    for line in open(MET):
        d = json.loads(line); done.add((d["keep"], d["rep"], d["condition"], d["reference"]))

base = {s: ad.read_h5ad(f"processed/{label}_fused_seed{s}.h5ad") for s in SEEDS}
f0 = base[2022]
xy = f0.obsm["spatial"].astype(float)
genes = f0.var_names
counts = f0.X
atac = f0.obsm["X_atac_lsi"]
for s in SEEDS:   # all seed files must hold identical spots, genes, counts, ATAC
    assert (base[s].obs_names == f0.obs_names).all() and (base[s].var_names == genes).all()
    assert np.allclose(base[s].obsm["X_atac_lsi"], atac)
C = L.spatial_connectivity(xy)
res_name = L.RESOURCE[label]
lognorm0 = f0.layers["lognorm"]
inter = L.fixed_interactions(lognorm0, genes, C, res_name)
inter_names = [f"{l}^{r}" for l, r in inter]
# complexes are written as subunits joined by '_' (LIANA complex_sep); expand to single genes
lr_genes = sorted({sub for p in inter for g in p for sub in g.split("_")})
gi = genes.get_indexer(lr_genes)
assert (gi >= 0).all(), [g for g, i in zip(lr_genes, gi) if i < 0]
n_complex = sum("_" in g for p in inter for g in p)
print(f"[{label}] spots {f0.n_obs}, LR pairs {len(inter)}, LR genes {len(lr_genes)}, complex members {n_complex}", flush=True)

W_spa = L.knn_smoother(xy)
W_atac = L.knn_smoother(atac)

def expr_for(cond, lognorm, rna_pcs, sg_emb):
    X = lognorm[:, gi].toarray() if hasattr(lognorm, "toarray") else lognorm[:, gi]
    if cond == "RAW": return X
    W = {"RNA_KNN": lambda: L.knn_smoother(rna_pcs), "SPA_KNN": lambda: W_spa,
         "ATAC_KNN": lambda: W_atac, "FUSED": lambda: L.knn_smoother(sg_emb)}[cond]()
    return np.asarray(W @ X)

def ccc(X):
    g, loc = L.run_bivariate(X, pd.Index(lr_genes), C, inter, res_name)
    g = g.reindex(inter_names); loc = loc[inter_names]
    assert g.notna().all()
    return g.values, loc.values.astype(np.float32)

def metrics(g, loc, g_ref, loc_ref):
    rho = spearmanr(g, g_ref).correlation
    top = set(np.argsort(-g)[:TOPK]); top_r = set(np.argsort(-g_ref)[:TOPK])
    jac = len(top & top_r) / len(top | top_r)
    rs = []
    for j in range(loc.shape[1]):
        a, b = loc[:, j], loc_ref[:, j]
        m = np.isfinite(a) & np.isfinite(b)
        if m.sum() > 10 and a[m].std() > 0 and b[m].std() > 0:
            rs.append(np.corrcoef(a[m], b[m])[0, 1])
    return dict(spearman_global=float(rho), jaccard_top25=float(jac),
                local_r_mean=float(np.mean(rs)), local_pairs_used=len(rs))

glob_rows = []
def log_global(keep, rep, cond, g):
    glob_rows.append(pd.Series(g, index=inter_names, name=f"{keep}|{rep}|{cond}"))

# ---- references on full data ----
t0 = time.time()
rna_pcs0 = f0.obsm["X_rna_pca"]
ref = {}
for cond in ["RAW", "RNA_KNN", "SPA_KNN", "ATAC_KNN"]:
    ref[(cond, None)] = ccc(expr_for(cond, lognorm0, rna_pcs0, None))
    log_global(1.0, -1, cond, ref[(cond, None)][0])
for s in SEEDS:
    ref[("FUSED", s)] = ccc(expr_for("FUSED", lognorm0, rna_pcs0, base[s].obsm["X_spatialglue"]))
    log_global(1.0, s, "FUSED", ref[("FUSED", s)][0])
print(f"[{label}] references done in {time.time()-t0:.0f}s", flush=True)

def write(row):
    with open(MET, "a") as fh: fh.write(json.dumps(row) + "\n")

# unperturbed: each condition vs RAWFULL (how much smoothing changes the answer) + seed effect
for cond in ["RNA_KNN", "SPA_KNN", "ATAC_KNN"]:
    if (1.0, -1, cond, "RAWFULL") not in done:
        write(dict(label=label, keep=1.0, rep=-1, seed=None, condition=cond, reference="RAWFULL",
                   **metrics(*ref[(cond, None)], *ref[("RAW", None)])))
for i, s in enumerate(SEEDS):
    if (1.0, i, "FUSED", "RAWFULL") not in done:
        write(dict(label=label, keep=1.0, rep=i, seed=s, condition="FUSED", reference="RAWFULL",
                   **metrics(*ref[("FUSED", s)], *ref[("RAW", None)])))
for i, j in [(0, 1), (0, 2), (1, 2)]:
    key = (1.0, 10 * i + j, "FUSED", "OTHERSEED")
    if key not in done:
        write(dict(label=label, keep=1.0, rep=10 * i + j, seed=f"{SEEDS[i]}v{SEEDS[j]}", condition="FUSED",
                   reference="OTHERSEED", **metrics(*ref[("FUSED", SEEDS[i])], *ref[("FUSED", SEEDS[j])])))

# ---- perturbed runs ----
CONDS = ["RAW", "RNA_KNN", "SPA_KNN", "ATAC_KNN", "FUSED"]
for keep in KEEPS:
    for r, s in enumerate(SEEDS):
        if all((keep, r, c, ref_) in done for c in CONDS for ref_ in ["SELF", "RAWFULL"]):
            continue
        t1 = time.time()
        thin = L.thin_counts(counts, keep, seed=s + int(keep * 1000))
        lognorm, pcs = L.rna_features(thin, genes, s)
        emb = L.spatialglue(pcs, atac, xy, s)
        for cond in CONDS:
            g, loc = ccc(expr_for(cond, lognorm, pcs, emb))
            log_global(keep, r, cond, g)
            self_ref = ref[(cond, s)] if cond == "FUSED" else ref[(cond, None)]
            for refname, rr in [("SELF", self_ref), ("RAWFULL", ref[("RAW", None)])]:
                if (keep, r, cond, refname) not in done:
                    write(dict(label=label, keep=keep, rep=r, seed=s, condition=cond,
                               reference=refname, **metrics(g, loc, *rr)))
        print(f"[{label}] keep={keep} rep={r} done in {time.time()-t1:.0f}s", flush=True)

pd.concat(glob_rows, axis=1).to_csv(GLB, sep="\t")
print(f"[{label}] ALL DONE", flush=True)
