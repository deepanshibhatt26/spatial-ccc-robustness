#!/bin/bash
# Full pipeline for the paper, in the order it was run. Run from the repository root.
# Input files must first be placed as described in data/README.md (raw/, raw2/, ref/).
# Hardware used: 2 CPU cores, 7 GB RAM; the complete run takes several days on such a machine.
set -euo pipefail
export PYTHONPATH=scripts
mkdir -p processed results/ccc figures logs

MM10=ref/gencode.vM25.basic.annotation.gff3.gz
HG38=ref/gencode.v32.basic.annotation.gff3.gz

# ---- Step 1: load RNA and build ATAC tile matrices ----
# Study 1 (GSE205055)
python scripts/02_load_rna.py raw/GSM6204636_MouseBrain_20um_matrix.tsv.gz ref/MouseBrain_20um_spatial/tissue_positions_list.csv processed/M1_rna.h5ad M1
python scripts/02_load_rna.py raw/GSM6753041_MouseBrain_20um_repATAC_matrix.tsv.gz ref/MouseBrain_20um_repATAC_spatial/tissue_positions_list.csv processed/REP_rna.h5ad REP
python scripts/02_load_rna.py raw/GSM6753043_MouseBrain_20um_100barcodes_ATAC_matrix.tsv.gz ref/MouseBrain_20um_100barcodes_ATAC_spatial/tissue_positions_list.csv processed/M2_rna.h5ad M2
python scripts/02_load_rna.py raw/GSM6206885_HumanBrain_50um_matrix.tsv.gz ref/HumanBrain_50um_spatial/tissue_positions_list.csv processed/HUM_rna.h5ad HUM
python scripts/01_build_atac_matrix.py raw/GSM6204623_MouseBrain_20um_fragments.tsv.gz ref/MouseBrain_20um_spatial/tissue_positions_list.csv processed/M1_atac_tiles.h5ad M1 $MM10 mm10
python scripts/01_build_atac_matrix.py raw/GSM6758284_MouseBrain_20um_repATAC_fragments.tsv.gz ref/MouseBrain_20um_repATAC_spatial/tissue_positions_list.csv processed/REP_atac_tiles.h5ad REP $MM10 mm10
python scripts/01_build_atac_matrix.py raw/GSM6758285_MouseBrain_20um_100barcodes_ATAC_fragments.tsv.gz ref/MouseBrain_20um_100barcodes_ATAC_spatial/tissue_positions_list.csv processed/M2_atac_tiles.h5ad M2 $MM10 mm10
python scripts/01_build_atac_matrix.py raw/GSM6206884_HumanBrain_50um_fragments.tsv.gz ref/HumanBrain_50um_spatial/tissue_positions_list.csv processed/HUM_atac_tiles.h5ad HUM $HG38 hg38
# Study 2 (GSE308623): 02b also writes raw2/<label>_positions_clean.csv for the ATAC step
python scripts/02b_prep_ds2.py raw2/GSM9247588_05_P21S1_RNA_matrix.csv.gz raw2/GSM9247588_05_P21S1_tissue_positions_list.csv.gz P21S1
python scripts/02b_prep_ds2.py raw2/GSM9247591_06_LPC5S1_RNA_matrix.csv.gz raw2/GSM9247591_06_LPC5S1_tissue_positions_list.csv.gz LPC5S1
python scripts/02b_prep_ds2.py raw2/GSM9247592_06_LPC5S2_RNA_matrix.csv.gz raw2/GSM9247592_06_LPC5S2_tissue_positions_list.csv.gz LPC5S2
python scripts/01_build_atac_matrix.py raw2/GSM9249004_05_P21S1_atac_fragments.tsv.gz raw2/P21S1_positions_clean.csv processed/P21S1_atac_tiles.h5ad P21S1 $MM10 mm10
python scripts/01_build_atac_matrix.py raw2/GSM9249007_06_LPC5S1_atac_fragments.tsv.gz raw2/LPC5S1_positions_clean.csv processed/LPC5S1_atac_tiles.h5ad LPC5S1 $MM10 mm10
python scripts/01_build_atac_matrix.py raw2/GSM9249008_06_LPC5S2_atac_fragments.tsv.gz raw2/LPC5S2_positions_clean.csv processed/LPC5S2_atac_tiles.h5ad LPC5S2 $MM10 mm10

# ---- Step 2: QC, preprocessing and SpatialGlue fusion (one default run + three seeds) ----
# QC: genes >= 200, fragments >= 1000; TSSE >= 4 for study-1 mouse, >= 3 for the human section and study 2
for L in M1 REP M2 HUM P21S1 LPC5S1 LPC5S2; do
  case $L in M1|REP|M2) TSSE=4 ;; *) TSSE=3 ;; esac
  python scripts/03_qc_fusion.py $L 200 $TSSE 1000 2022 ""                      > logs/${L}_fusion.txt 2>&1
  for S in 2022 7 42; do
    python scripts/03_qc_fusion.py $L 200 $TSSE 1000 $S _seed$S                >> logs/${L}_fusion.txt 2>&1
  done
  python scripts/04_check_fusion.py $L                                          >> logs/${L}_fusion.txt 2>&1   # domains, coherence (Fig. 2)
done
python scripts/05_seed_stability.py M1 REP M2 HUM            # seed stability, study 1 -> results/seed_stability.tsv
python scripts/05b_seed_stability_ds2.py P21S1 LPC5S1 LPC5S2 # seed stability, study 2 -> results/seed_stability_ds2.tsv
python scripts/06_test_lib.py M1                             # checks that the experiment code reproduces step 2

# ---- Step 3: RNA dropout experiment and communication inference ----
for L in M1 REP M2 HUM P21S1 LPC5S1 LPC5S2; do
  python scripts/07_run_ccc_experiment.py $L  > logs/${L}_ccc.txt 2>&1   # Raw, RNA-kNN, Spatial-kNN, ATAC-kNN, Fusion
  python scripts/07b_add_atac_gated.py $L    >> logs/${L}_ccc.txt 2>&1   # ATAC-gated
done
for L in M1 REP; do
  python scripts/07d_add_multisp.py $L       >> logs/${L}_ccc.txt 2>&1   # second fusion model (MultiSP)
done

# ---- Step 4: statistics and figures ----
python scripts/08_analyse_all.py                 # Tables II-IV source: results/ccc_summary_all.tsv, ccc_paired_tests_*.tsv
python scripts/10_section_and_multisp_tests.py   # section-level and MultiSP tests: results/section_and_multisp_tests.tsv
python scripts/09_fig_maps.py                    # Fig. 4
