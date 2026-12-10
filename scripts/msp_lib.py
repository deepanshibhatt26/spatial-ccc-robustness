"""MultiSP (Mo, Zou & Jin, Cell Genomics 2026) as a second GNN/VAE fusion method.

Settings: modality 'RNA and ATAC', data_type 'Spatial_ATAC_RNA_seq' (the package's preset for
spatial ATAC-RNA-seq: 50 pre-training + 50 training epochs, loss weights [1,10,1], adversarial
weight 0.01), RNA decoder ZINB, ATAC decoder MSE on the same exact LSI used for SpatialGlue
(so ATAC input is identical across methods), 3 spatial neighbours (package default), CPU.
Output: the joint embedding obsm['MultiSP'].
"""
import sys, os
import numpy as np
import anndata as ad
import scipy.sparse as sp
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "third_party"))
from multisp import MultiSP


def multisp_embed(counts, var_names, xy, atac_lsi, seed):
    torch.set_num_threads(2)
    r = ad.AnnData(sp.csr_matrix(counts, dtype=np.float32))
    r.var_names = list(var_names)
    r.obsm["spatial"] = np.asarray(xy, dtype=float)
    t = ad.AnnData(np.zeros((r.n_obs, 1), dtype=np.float32))
    t.obsm["spatial"] = r.obsm["spatial"].copy()
    t.obsm["X_lsi"] = np.asarray(atac_lsi, dtype=np.float32)
    m = MultiSP({"adata_omics1": r, "adata_omics2": t}, modality_type="RNA and ATAC",
                data_type="Spatial_ATAC_RNA_seq", decoder_type1="ZINB", decoder_type2="MSE",
                device=torch.device("cpu"), random_seed=seed)
    a1, _ = m.train()
    return np.asarray(a1.obsm["MultiSP"])
