"""Dataset 2 (GSE308623, Zhang et al. 2025 Nature) — load RNA CSV + positions into the same
AnnData format that 02_load_rna.py produces, and write a cleaned positions CSV that
01_build_atac_matrix.py can read unchanged.

Usage: python 02b_prep_ds2.py <RNA_matrix.csv.gz> <tissue_positions_list.csv.gz> <label>
Differences from GSE205055 handled here:
  * RNA is CSV; three slices are genes x spots, P21S2 is spots x genes (detected automatically).
  * Some barcodes carry a '-1' suffix -> stripped everywhere.
  * Position fields can contain trailing spaces -> stripped.
  * Spatial coordinates = array (row, col) grid indices, so that neighbour graphs and the
    CCC kernel (bandwidth = median nearest-spot distance) are defined on the measured grid.
Outputs: processed/<label>_rna.h5ad, raw2/<label>_positions_clean.csv
"""
import sys, gzip
import numpy as np
import pandas as pd
import scipy.sparse as sp
import anndata as ad

mat, pos_gz, label = sys.argv[1:4]
strip = lambda s: s[:-2] if s.endswith("-1") else s

# ---- positions ----
pos = pd.read_csv(pos_gz, header=None, dtype=str).apply(lambda c: c.str.strip())
pos.columns = ["barcode", "in_tissue", "row", "col", "px_row", "px_col"]
pos["barcode"] = pos["barcode"].map(strip)
for c in ["in_tissue", "row", "col"]:
    pos[c] = pos[c].astype(int)
assert pos.barcode.is_unique
clean = pos[["barcode", "in_tissue", "row", "col"]].copy()
clean["px_row"], clean["px_col"] = clean["row"], clean["col"]   # grid coordinates
clean_csv = f"raw2/{label}_positions_clean.csv"
clean.to_csv(clean_csv, header=False, index=False)
pos = clean.set_index("barcode")

# ---- RNA ----
with gzip.open(mat, "rt") as fh:
    header = fh.readline().rstrip("\n").split(",")
first = header[1].strip('"')
genes_as_rows = len(first) == 16 or first.endswith("-1")  # header holds barcodes
blocks, names = [], []
for ch in pd.read_csv(mat, index_col=0, chunksize=2000):
    v = ch.to_numpy(dtype=np.float32)
    assert (v >= 0).all() and np.array_equal(v, np.round(v)), "non-integer counts"
    blocks.append(sp.csr_matrix(v))
    names.extend(ch.index.astype(str).tolist())
    cols = ch.columns.astype(str)
M = sp.vstack(blocks).tocsr()
if genes_as_rows:
    genes, barcodes, X = pd.Index(names), pd.Index([strip(c) for c in cols]), M.T.tocsr()
else:
    genes, barcodes, X = pd.Index(cols), pd.Index([strip(b) for b in names]), M
print(f"[{label}] orientation: {'genes x spots' if genes_as_rows else 'spots x genes'}; "
      f"{X.shape[0]} spots x {X.shape[1]} genes")
assert barcodes.is_unique and genes.is_unique
missing = set(barcodes) - set(pos.index)
assert not missing, f"{len(missing)} RNA barcodes missing from positions"

adata = ad.AnnData(X, obs=pd.DataFrame(index=barcodes), var=pd.DataFrame(index=genes))
adata.obs["array_row"] = pos.loc[barcodes, "row"].values
adata.obs["array_col"] = pos.loc[barcodes, "col"].values
adata.obs["in_tissue"] = pos.loc[barcodes, "in_tissue"].values
adata.obsm["spatial"] = pos.loc[barcodes, ["px_col", "px_row"]].values.astype(float)
adata.obs["total_counts"] = np.asarray(X.sum(1)).ravel()
adata.obs["n_genes"] = np.asarray((X > 0).sum(1)).ravel()
mt = adata.var_names.str.lower().str.startswith("mt-")
adata.obs["pct_mt"] = 100 * np.asarray(X[:, mt].sum(1)).ravel() / np.maximum(adata.obs["total_counts"], 1)
o = adata.obs
print(f"[{label}] spots in tissue: {(o.in_tissue==1).sum()}/{adata.n_obs}; mito genes: {mt.sum()}")
for c in ["total_counts", "n_genes", "pct_mt"]:
    q = o[c].quantile([0, .05, .5, .95, 1]).round(1).tolist()
    print(f"[{label}] {c}: min/5%/median/95%/max = {q}")
adata.write_h5ad(f"processed/{label}_rna.h5ad", compression="gzip")
print(f"[{label}] saved processed/{label}_rna.h5ad and {clean_csv}")
