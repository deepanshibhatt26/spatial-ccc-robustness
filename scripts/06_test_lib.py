"""Tests for ccc_lib before the experiment runs.

1. Reproduction: rna_features + spatialglue on unperturbed counts (seed 2022) must equal
   the stored X_rna_pca / X_spatialglue from step 2.
2. Thinning: keep_frac=0.6 keeps ~60% of reads; keep_frac=1 is unchanged.
3. Smoother rows sum to 1; the fixed interaction list gives identical scores when rerun.
"""
import sys
import numpy as np
import anndata as ad
import ccc_lib as L

label = sys.argv[1] if len(sys.argv) > 1 else "M1"
f = ad.read_h5ad(f"processed/{label}_fused_seed2022.h5ad")
xy = f.obsm["spatial"].astype(float)
counts = f.X

# 2. thinning
t1 = L.thin_counts(counts, 1.0, 0)
assert abs(t1.sum() - counts.sum()) < 1e-3
t6 = L.thin_counts(counts, 0.6, 0)
frac = t6.sum() / counts.sum()
assert 0.59 < frac < 0.61, frac
print(f"thinning OK: kept {frac:.4f} of reads at keep_frac=0.6")

# 1. reproduction
lognorm, pcs = L.rna_features(counts, f.var_names, 2022)
d_ln = float(np.abs(lognorm.toarray() - f.layers["lognorm"].toarray()).max())
d_pc = float(np.abs(np.abs(pcs) - np.abs(f.obsm["X_rna_pca"])).max())
print(f"lognorm max diff {d_ln:.2e}; RNA PCA max |diff| {d_pc:.2e}")
assert d_ln < 1e-5 and d_pc < 1e-3
emb = L.spatialglue(pcs, f.obsm["X_atac_lsi"], xy, 2022)
d_sg = float(np.abs(emb - f.obsm["X_spatialglue"]).max())
print(f"SpatialGlue reproduction max diff {d_sg:.2e}")
assert d_sg < 1e-4

# 3. smoother + bivariate determinism
W = L.knn_smoother(pcs)
assert np.allclose(np.asarray(W.sum(1)).ravel(), 1.0)
C = L.spatial_connectivity(xy)
inter = L.fixed_interactions(lognorm, f.var_names, C, L.RESOURCE[label])
g1, _ = L.run_bivariate(lognorm, f.var_names, C, inter, L.RESOURCE[label])
g2, _ = L.run_bivariate(lognorm, f.var_names, C, inter, L.RESOURCE[label])
assert len(g1) == len(inter) and np.allclose(g1.values, g2.values)
print(f"fixed interactions: {len(inter)}; bivariate deterministic OK")
print("ALL TESTS PASSED")
