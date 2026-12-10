"""Step 2: QC, preprocessing and SpatialGlue RNA+ATAC fusion for one section.

Usage: python 03_qc_fusion.py <label> [min_genes] [min_tsse] [min_frags] [seed] [out_tag]
Inputs : processed/<label>_rna.h5ad, processed/<label>_atac_tiles.h5ad
Output : processed/<label>_fused.h5ad  (RNA counts + log-normalised layer,
         obsm: X_rna_pca (RNA-only embedding), X_atac_lsi, X_spatialglue (fused))

Preprocessing follows the SpatialGlue spatial-ATAC-RNA tutorial (Long et al. 2024):
RNA  : filter genes (>=10 spots), 3,000 HVGs (seurat_v3 on counts), normalise 1e4, log1p,
       scale, PCA (50; exact full SVD, deterministic — randomized PCA proved unstable across seeds)
ATAC : binarise tiles, keep the 50,000 most frequently accessible tiles, TF-IDF + LSI (50 comps,
       first component dropped as it tracks depth). LSI uses the same TF-IDF/log/standardise steps
       as SpatialGlue's lsi(), but an EXACT truncated SVD (ARPACK, fixed start vector) instead of
       randomized_svd, which proved seed-dependent and unconverged (15-NN overlap 0.25 between
       seeds). ATAC features are therefore identical for every seed.
Fusion: SpatialGlue datatype 'Spatial-epigenome-transcriptome' (6 spatial neighbours,
        1,600 epochs, default weights), CPU, fixed seed.
"""
import sys, time, json
import numpy as np
import scanpy as sc
import anndata as ad
import scipy.sparse as sp
import torch
from sklearn.decomposition import PCA
from SpatialGlue.preprocess import construct_neighbor_graph, tfidf, fix_seed
from scipy.sparse.linalg import svds
import sklearn


def exact_lsi(X, n_components=51):
    """Seurat-v3-style LSI exactly as SpatialGlue.lsi (TF-IDF, L1 row-normalise, log1p(x*1e4),
    drop 1st comp, row-standardise), but with a deterministic exact SVD (ARPACK, fixed v0).
    Computed in place on a float64 CSR copy to limit memory on large sections."""
    Xn = sp.csr_matrix(X, dtype=np.float64, copy=True)
    n = Xn.shape[0]
    idf = n / np.asarray(Xn.sum(axis=0)).ravel()
    rows = np.repeat(np.arange(n), np.diff(Xn.indptr))
    tf_den = np.asarray(Xn.sum(axis=1)).ravel()
    Xn.data *= idf[Xn.indices] / tf_den[rows]             # TF-IDF
    l1 = np.asarray(np.abs(Xn).sum(axis=1)).ravel()
    Xn.data /= l1[rows]                                   # L1 row normalisation
    Xn.data = np.log1p(Xn.data * 1e4)
    del rows
    v0 = np.random.default_rng(0).standard_normal(min(Xn.shape))
    U, S, _ = svds(Xn, k=n_components, v0=v0, tol=0)
    U = U[:, np.argsort(-S)]
    U = U - U.mean(axis=1, keepdims=True)
    U /= U.std(axis=1, ddof=1, keepdims=True)
    return U[:, 1:]


from SpatialGlue.SpatialGlue_pyG import Train_SpatialGlue

label = sys.argv[1]
MIN_GENES = int(sys.argv[2]) if len(sys.argv) > 2 else 200
MIN_TSSE = float(sys.argv[3]) if len(sys.argv) > 3 else 4.0
MIN_FRAGS = int(sys.argv[4]) if len(sys.argv) > 4 else 1000
SEED = int(sys.argv[5]) if len(sys.argv) > 5 else 2022
OUT_TAG = sys.argv[6] if len(sys.argv) > 6 else ""
N_TILES = 50000
fix_seed(SEED)
torch.set_num_threads(2)

rna = ad.read_h5ad(f"processed/{label}_rna.h5ad")
atac = ad.read_h5ad(f"processed/{label}_atac_tiles.h5ad")
common = rna.obs_names.intersection(atac.obs_names)
rna, atac = rna[common].copy(), atac[common].copy()
log = {"label": label, "seed": SEED, "spots_paired": int(len(common))}

# ---- spot QC (both modalities must pass) ----
keep = ((rna.obs.n_genes >= MIN_GENES).values
        & (atac.obs.tsse >= MIN_TSSE).values
        & (atac.obs.n_fragment >= MIN_FRAGS).values)
log.update(qc={"min_genes": MIN_GENES, "min_tsse": MIN_TSSE, "min_frags": MIN_FRAGS,
               "fail_rna": int((rna.obs.n_genes < MIN_GENES).sum()),
               "fail_tsse": int((atac.obs.tsse < MIN_TSSE).sum()),
               "fail_frags": int((atac.obs.n_fragment < MIN_FRAGS).sum()),
               "spots_kept": int(keep.sum())})
rna, atac = rna[keep].copy(), atac[keep].copy()

# ---- RNA ----
sc.pp.filter_genes(rna, min_cells=10)
rna.layers["counts"] = rna.X.copy()
sc.pp.highly_variable_genes(rna, flavor="seurat_v3", n_top_genes=3000, layer="counts")
sc.pp.normalize_total(rna, target_sum=1e4)
sc.pp.log1p(rna)
rna.layers["lognorm"] = rna.X.copy()
hv = rna[:, rna.var.highly_variable].copy()
sc.pp.scale(hv, max_value=10)
rna_pca = PCA(n_components=50, svd_solver="full").fit_transform(hv.X)
rna.obsm["feat"] = rna_pca
rna.obsm["X_rna_pca"] = rna_pca
log["rna_genes_after_filter"] = int(rna.n_vars)

# ---- ATAC ----
import gc, os
atac_obs = atac.obs.copy()
Xb = atac.X.tocsr(); del atac; gc.collect()
Xb.data[:] = 1
freq = np.asarray(Xb.sum(0)).ravel().astype(np.int64)  # int64: unsigned counts break -freq sorting
top = np.argsort(-freq, kind="stable")[:N_TILES]
assert freq[top].min() > 0, "selected an empty tile"
atac_sel = ad.AnnData(Xb[:, np.sort(top)].astype(np.float32), obs=atac_obs.copy())
del Xb; gc.collect()
atac_sel.obsm["spatial"] = rna.obsm["spatial"].copy()
lsi_cache = f"processed/{label}_atac_lsi_tsse{MIN_TSSE:g}.npy"   # deterministic: compute once
if os.path.exists(lsi_cache):
    atac_sel.obsm["X_lsi"] = np.load(lsi_cache)
    assert atac_sel.obsm["X_lsi"].shape[0] == atac_sel.n_obs
else:
    atac_sel.obsm["X_lsi"] = exact_lsi(atac_sel.X, n_components=51)
    np.save(lsi_cache, atac_sel.obsm["X_lsi"])
atac_sel.obsm["feat"] = atac_sel.obsm["X_lsi"].copy()
log["atac_tiles_used"] = int(atac_sel.n_vars)
log["atac_tile_min_spots"] = int(freq[top].min())

# ---- SpatialGlue fusion ----
data = construct_neighbor_graph(rna, atac_sel, datatype="Spatial-epigenome-transcriptome")
t0 = time.time()
model = Train_SpatialGlue(data, datatype="Spatial-epigenome-transcriptome",
                          device=torch.device("cpu"), random_seed=SEED)
out = model.train()
log["fusion_seconds"] = round(time.time() - t0, 1)
log["fusion_epochs"] = model.epochs

res = ad.AnnData(rna.layers["counts"], obs=rna.obs.copy(), var=rna.var.copy())
res.layers["lognorm"] = rna.layers["lognorm"]
res.obsm["spatial"] = rna.obsm["spatial"]
res.obsm["X_rna_pca"] = rna_pca
res.obsm["X_atac_lsi"] = atac_sel.obsm["X_lsi"]
res.obsm["X_spatialglue"] = out["SpatialGlue"]
res.obsm["sg_alpha"] = out["alpha"]          # per-spot modality attention weights (RNA, ATAC)
res.obs["tsse"] = atac_obs["tsse"].values
res.obs["n_fragment"] = atac_obs["n_fragment"].values
res.uns["step2_log"] = json.dumps(log)
res.write_h5ad(f"processed/{label}_fused{OUT_TAG}.h5ad", compression="gzip")
a = out["alpha"]
log["mean_attention_rna_atac"] = [round(float(x), 3) for x in a.mean(0)]
print(json.dumps(log, indent=1))
