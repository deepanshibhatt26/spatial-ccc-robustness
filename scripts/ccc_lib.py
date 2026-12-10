"""Shared functions for Step 3 (CCC robustness experiment).

All preprocessing mirrors scripts/03_qc_fusion.py exactly, so that a run on the
unperturbed data with the same seed reproduces the stored SpatialGlue embedding
(tested in 06_test_lib.py).
"""
import numpy as np
import scipy.sparse as sp
import scanpy as sc
import anndata as ad
import torch
import liana as li
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from SpatialGlue.preprocess import construct_neighbor_graph, fix_seed
from SpatialGlue.SpatialGlue_pyG import Train_SpatialGlue

K_SMOOTH = 15          # neighbours (incl. self) for expression smoothing
RESOURCE = {"M1": "mouseconsensus", "REP": "mouseconsensus",
            "M2": "mouseconsensus", "HUM": "consensus",
            # dataset 2 (GSE308623, mouse)
            "P21S1": "mouseconsensus", "P21S2": "mouseconsensus",
            "LPC5S1": "mouseconsensus", "LPC5S2": "mouseconsensus"}


def thin_counts(counts, keep_frac, seed):
    """Binomial thinning: each read kept with prob keep_frac (simulates RNA dropout)."""
    X = sp.csr_matrix(counts, dtype=np.float32, copy=True)
    if keep_frac >= 1.0:
        return X
    rng = np.random.default_rng(seed)
    X.data = rng.binomial(X.data.astype(np.int64), keep_frac).astype(np.float32)
    X.eliminate_zeros()
    return X


def rna_features(counts, var_names, seed):
    """lognorm matrix + 50-PC RNA embedding (same steps as 03_qc_fusion.py)."""
    a = ad.AnnData(counts.copy())
    a.var_names = var_names
    a.layers["counts"] = a.X.copy()
    sc.pp.highly_variable_genes(a, flavor="seurat_v3", n_top_genes=3000, layer="counts")
    sc.pp.normalize_total(a, target_sum=1e4)
    sc.pp.log1p(a)
    lognorm = a.X.copy()
    hv = a[:, a.var.highly_variable].copy()
    sc.pp.scale(hv, max_value=10)
    pcs = PCA(n_components=50, svd_solver="full").fit_transform(hv.X)
    return lognorm, pcs


SG_SPATIAL_K = 6       # SpatialGlue's own spatial neighbours for 'Spatial-epigenome-transcriptome'
SG_GATED_POOL = 12     # candidate pool for the ATAC-gated spatial graph (fixed a priori = 2 x 6)


def atac_gated_adjacency(xy, atac, k=SG_SPATIAL_K, pool=SG_GATED_POOL):
    """ATAC-gated spatial graph in SpatialGlue's edge-list format (self excluded):
    among the `pool` nearest physical spots, keep the k with the highest ATAC cosine."""
    import pandas as pd
    n = xy.shape[0]
    cand = NearestNeighbors(n_neighbors=pool + 1).fit(xy).kneighbors(xy, return_distance=False)
    cand = np.array([row[row != i][:pool] for i, row in enumerate(cand)])   # drop self
    A = atac / np.linalg.norm(atac, axis=1, keepdims=True)
    sim = np.einsum("id,ijd->ij", A, A[cand])
    nb = np.take_along_axis(cand, np.argsort(-sim, axis=1, kind="stable")[:, :k], axis=1)
    adj = pd.DataFrame({"x": np.repeat(np.arange(n), k), "y": nb.ravel(), "value": np.ones(n * k)})
    return adj


def spatialglue(rna_pcs, atac_lsi, xy, seed, gated=False):
    """Run SpatialGlue (Spatial-epigenome-transcriptome settings).
    gated=True replaces SpatialGlue's 6-nearest-spot spatial graph (both modalities) by the
    ATAC-gated spatial graph; everything else (feature graphs, model, training) unchanged."""
    fix_seed(seed)
    torch.set_num_threads(2)
    r = ad.AnnData(np.zeros((rna_pcs.shape[0], 1), dtype=np.float32))
    t = ad.AnnData(np.zeros((rna_pcs.shape[0], 1), dtype=np.float32))
    for x, f in ((r, rna_pcs), (t, atac_lsi)):
        x.obsm["spatial"] = xy
        x.obsm["feat"] = np.asarray(f, dtype=np.float64)
    data = construct_neighbor_graph(r, t, datatype="Spatial-epigenome-transcriptome")
    if gated:
        g = atac_gated_adjacency(xy, np.asarray(atac_lsi, dtype=np.float64))
        assert len(g) == len(data["adata_omics1"].uns["adj_spatial"])   # same number of edges
        data["adata_omics1"].uns["adj_spatial"] = g
        data["adata_omics2"].uns["adj_spatial"] = g.copy()
    m = Train_SpatialGlue(data, datatype="Spatial-epigenome-transcriptome",
                          device=torch.device("cpu"), random_seed=seed)
    return m.train()["SpatialGlue"]


def knn_smoother(emb, k=K_SMOOTH):
    """Row-normalised kNN averaging matrix (self included) in an embedding space."""
    idx = NearestNeighbors(n_neighbors=k).fit(emb).kneighbors(emb, return_distance=False)
    n = emb.shape[0]
    W = sp.csr_matrix((np.full(n * k, 1.0 / k), (np.repeat(np.arange(n), k), idx.ravel())),
                      shape=(n, n))
    return W


POOL_GATED = 30        # physical candidate pool for ATAC-gated smoothing (fixed a priori = 2 x K)


def atac_gated_smoother(xy, atac, k=K_SMOOTH, pool=POOL_GATED):
    """ATAC-gated spatial smoothing: for each spot take its `pool` nearest spots in physical
    space, then keep the k (self included) with the highest ATAC similarity (cosine of LSI
    vectors). Neighbours are therefore both close AND chromatin-similar; deterministic and
    unaffected by RNA dropout. Row-normalised, uniform weights 1/k."""
    n = xy.shape[0]
    cand = NearestNeighbors(n_neighbors=pool).fit(xy).kneighbors(xy, return_distance=False)
    A = atac / np.linalg.norm(atac, axis=1, keepdims=True)
    sim = np.einsum("id,ijd->ij", A, A[cand])          # cosine(spot, each candidate)
    sim[cand == np.arange(n)[:, None]] = np.inf         # always keep self
    order = np.argsort(-sim, axis=1, kind="stable")[:, :k]
    idx = np.take_along_axis(cand, order, axis=1)
    assert (idx == np.arange(n)[:, None]).any(axis=1).all(), "self missing"
    W = sp.csr_matrix((np.full(n * k, 1.0 / k), (np.repeat(np.arange(n), k), idx.ravel())),
                      shape=(n, n))
    return W


def spatial_connectivity(xy):
    """LIANA Gaussian kernel, bandwidth = median nearest-spot distance, cutoff 0.1."""
    s = float(np.median(NearestNeighbors(n_neighbors=2).fit(xy).kneighbors(xy)[0][:, 1]))
    tmp = ad.AnnData(np.zeros((xy.shape[0], 1), dtype=np.float32))
    tmp.obsm["spatial"] = xy
    C = li.pp.spatial_neighbors(tmp, bandwidth=s, cutoff=0.1, set_diag=True, inplace=False).tocsr()
    C.eliminate_zeros()
    return C


def run_bivariate(expr, var_names, xy_conn, interactions, resource_name):
    """LIANA+ bivariate: local cosine + global Moran's R for a FIXED list of LR pairs."""
    a = ad.AnnData(sp.csr_matrix(expr, dtype=np.float32))
    a.var_names = var_names
    a.obsp["spatial_connectivities"] = xy_conn
    res = li.mt.bivariate(a, local_name="cosine", global_name="morans",
                          interactions=interactions, n_perms=None, nz_prop=0.0)
    glob = res.var["morans"].astype(float)
    local = res.to_df()          # spots x interactions
    return glob, local


def fixed_interactions(lognorm, var_names, xy_conn, resource_name, nz_prop=0.05):
    """LR pairs expressed in >=5% of spots in the UNPERTURBED raw data (frozen per section)."""
    a = ad.AnnData(sp.csr_matrix(lognorm, dtype=np.float32))
    a.var_names = var_names
    a.obsp["spatial_connectivities"] = xy_conn
    res = li.mt.bivariate(a, local_name="cosine", global_name="morans",
                          resource_name=resource_name, n_perms=None, nz_prop=nz_prop)
    return list(zip(res.var["ligand"], res.var["receptor"]))
