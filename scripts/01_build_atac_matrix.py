"""Step 1, Check 2: build a spatial ATAC tile matrix from a fragments file.

Usage: python 01_build_atac_matrix.py <fragments.tsv.gz> <tissue_positions_list.csv> <out.h5ad> <label> [gff3] [genome: mm10|hg38]
- Keeps only in-tissue spots (column 2 == 1 in the positions file).
- Fragment barcodes carry a '-1' suffix; it is stripped so they match RNA/positions barcodes.
- Genome: mm10 for mouse (verified from fragment coordinates), hg38 for human (verified: chr3 reads exceed hg19 length).
- Tile matrix: 5 kb bins (SnapATAC2 default), no TSS/fragment filtering at this step;
  QC metrics are stored so that filtering is a separate, documented decision.
"""
import sys
import pandas as pd
import snapatac2 as snap

frag, pos_csv, out, label = sys.argv[1:5]
GENOME = {"mm10": snap.genome.mm10, "hg38": snap.genome.hg38}[sys.argv[6] if len(sys.argv) > 6 else "mm10"]

pos = pd.read_csv(pos_csv, header=None,
                  names=["barcode", "in_tissue", "row", "col", "px_row", "px_col"])
in_tissue = pos.loc[pos.in_tissue == 1, "barcode"].tolist()
whitelist = [b + "-1" for b in in_tissue]
print(f"[{label}] in-tissue spots in positions file: {len(in_tissue)}")

import os
backed = out.replace(".h5ad", "_backed.h5ad")   # disk-backed to limit RAM on large sections
if os.path.exists(backed):
    os.remove(backed)
bk = snap.pp.import_fragments(
    frag,
    chrom_sizes=GENOME,
    whitelist=whitelist,
    min_num_fragments=0,      # keep every in-tissue spot; QC decided later
    sorted_by_barcode=False,
    file=backed,
)
print(f"[{label}] spots imported: {bk.n_obs}")

if len(sys.argv) > 5:  # optional: local GENCODE vM25 GFF3 for TSS enrichment
    snap.metrics.tsse(bk, gene_anno=sys.argv[5])
else:
    print(f"[{label}] TSS enrichment skipped (no annotation file given)")
snap.pp.add_tile_matrix(bk, bin_size=5000)
X = bk.X[:].tocsr()                  # tile matrix only; fragments stay in the backed file
obs = bk.obs[:].to_pandas()
obs.index = list(bk.obs_names)
var_names = list(bk.var_names)
bk.close()

import anndata as ad
adata = ad.AnnData(X=X, obs=obs, var=__import__("pandas").DataFrame(index=var_names))

# strip '-1' so names equal the RNA/positions barcodes
adata.obs_names = [b[:-2] if b.endswith("-1") else b for b in adata.obs_names]
pos_idx = pos.set_index("barcode")
adata.obs["array_row"] = pos_idx.loc[adata.obs_names, "row"].values
adata.obs["array_col"] = pos_idx.loc[adata.obs_names, "col"].values
adata.obsm["spatial"] = pos_idx.loc[adata.obs_names, ["px_col", "px_row"]].values

print(f"[{label}] tile matrix: {adata.n_obs} spots x {adata.n_vars} tiles, "
      f"nnz={adata.X.nnz}")
print(f"[{label}] fragments per spot: median={adata.obs['n_fragment'].median():.0f}, "
      f"min={adata.obs['n_fragment'].min()}, max={adata.obs['n_fragment'].max()}")
if "tsse" in adata.obs:
    print(f"[{label}] TSS enrichment: median={adata.obs['tsse'].median():.2f}")
adata.write_h5ad(out, compression="gzip")
print(f"[{label}] saved {out}")
