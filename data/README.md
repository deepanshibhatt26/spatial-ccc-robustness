# Input data

All data are public on the Gene Expression Omnibus (GEO). Download the files below and place them
in the repository root as shown (these folders are ignored by git).

## Study 1 — GSE205055 (Zhang et al., *Nature* 2023) → `raw/`

| Section (code) | RNA matrix | ATAC fragments | Spatial positions |
|---|---|---|---|
| MouseBrain_20um (M1) | GSM6204636_MouseBrain_20um_matrix.tsv.gz | GSM6204623_MouseBrain_20um_fragments.tsv.gz | GSM6204636_MouseBrain_20um_spatial.tar.gz |
| MouseBrain_20um_repATAC (REP) | GSM6753041_MouseBrain_20um_repATAC_matrix.tsv.gz | GSM6758284_MouseBrain_20um_repATAC_fragments.tsv.gz | GSM6753041_MouseBrain_20um_repATAC_spatial.tar.gz |
| MouseBrain_20um_100barcodes (M2) | GSM6753043_MouseBrain_20um_100barcodes_ATAC_matrix.tsv.gz | GSM6758285_MouseBrain_20um_100barcodes_ATAC_fragments.tsv.gz | GSM6753043_MouseBrain_20um_100barcodes_ATAC_spatial.tar.gz |
| HumanBrain_50um (HUM) | GSM6206885_HumanBrain_50um_matrix.tsv.gz | GSM6206884_HumanBrain_50um_fragments.tsv.gz | GSM6206885_HumanBrain_50um_spatial.tar.gz |

Extract each `*_spatial.tar.gz` into `ref/<Section>_spatial/` so that, for example,
`ref/MouseBrain_20um_spatial/tissue_positions_list.csv` exists
(for the 100-barcode section the folder is `ref/MouseBrain_20um_100barcodes_ATAC_spatial/`).

## Study 2 — GSE308623 (Zhang et al., *Nature* 2025) → `raw2/`

| Section | RNA matrix | Spatial positions | ATAC fragments |
|---|---|---|---|
| P21S1 (healthy, postnatal day 21) | GSM9247588_05_P21S1_RNA_matrix.csv.gz | GSM9247588_05_P21S1_tissue_positions_list.csv.gz | GSM9249004_05_P21S1_atac_fragments.tsv.gz |
| LPC5S1 (LPC lesion, day 5) | GSM9247591_06_LPC5S1_RNA_matrix.csv.gz | GSM9247591_06_LPC5S1_tissue_positions_list.csv.gz | GSM9249007_06_LPC5S1_atac_fragments.tsv.gz |
| LPC5S2 (LPC lesion, day 5) | GSM9247592_06_LPC5S2_RNA_matrix.csv.gz | GSM9247592_06_LPC5S2_tissue_positions_list.csv.gz | GSM9249008_06_LPC5S2_atac_fragments.tsv.gz |

P21S2 (34,448 spots) was not analysed because it exceeded the compute budget.

## Gene annotation → `ref/`

- `gencode.vM25.basic.annotation.gff3.gz` (mouse, mm10) — GENCODE release M25
- `gencode.v32.basic.annotation.gff3.gz` (human, hg38) — GENCODE release 32

These are used only for the TSS enrichment (TSSE) quality metric.
