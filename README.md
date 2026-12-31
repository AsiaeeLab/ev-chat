# Mapping Extracellular Vesicle Communication Across Human Single-Cell Atlases with EVChat

Reproducible analysis and figure-generation archive for:

**Mapping Extracellular Vesicle Communication Across Human Single-Cell Atlases with EVChat**  
Amir Asiaee<sup>1,*</sup>, James P. Long<sup>2</sup>, and Heather H. Pua<sup>3,4,†</sup>  
<sup>1</sup>Department of Biostatistics, Vanderbilt University Medical Center, Nashville, TN, USA  
<sup>2</sup>Department of Biostatistics, The University of Texas MD Anderson Cancer Center, Houston, TX, USA  
<sup>3</sup>Department of Pathology, Microbiology and Immunology, Vanderbilt University Medical Center, Nashville, TN, USA  
<sup>4</sup>Center for Extracellular Vesicle Research, Vanderbilt University Medical Center, Nashville, TN, USA  
<sup>*</sup>Correspondence: `amir.asiaeetaheri@vumc.org`  
<sup>†</sup>Senior author.

---

## Biological Overview

Computational cell--cell communication tools typically infer extracellular vesicle (EV) signaling by feeding parent whole-cell abundances into ligand--receptor atlases. Here we directly pair isolated EV proteomes and matched parent whole-cell proteomes (or conditioned medium) with curated CellChatDB interactions and single-cell human recipient transcriptomes across 2,113 healthy tissue-cell groups (656 Cell Ontology categories) and 3,953 disease/TME groups (including 47 primary lung-adenocarcinoma TME categories) in the CELLxGENE Census (`2025-11-08`).

Key findings reproduced by this pipeline:

1. **Widespread EV-versus-cell divergence:** Replacing parent whole-cell proteomes with EV preparations in the Lourenço bladder carcinoma panel shifts closed-form standardized compatibility $Z$ across 478 of 656 human recipient cell types at 5% BH FDR (median $|\Delta Z| = 4.83$ replicate SDs overall; $6.10$ across discoveries), replicating in the Heck colorectal carcinoma panel ($\rho = +0.77$, 88.3% sign agreement; $\rho = +0.83$ across 168 shared interactions).
2. **Carcinoma-versus-AML lymphocyte inversion:** Epithelial carcinoma dUC EVs shift away from T and NK lymphocytes ($-8.4$ SD in bladder; $-5.1$ SD in colorectal; $-6.8$ SD across 144 transmembrane/GPI-anchored ligands) and toward endothelium and epithelium, whereas SEC-purified MOLM-14 AML EVs in the Blöchl panel invert polarity toward T and NK lymphocytes ($+11.0$ SD vs parent cells; $+4.6$ SD vs conditioned medium).
3. **Depth and mapping-null resilience:** Shifts persist under 20 random whole-cell depth-thinning draws (median 391 discoveries), 820 co-detected common genes (418 discoveries), exact six-line sign-flip tests (420 discoveries), and 499 within-class receptor-slot permutations (curated 478 vs null median 309, $p = 0.016$; cross-cohort $\rho = +0.83$ vs $+0.62$, $p = 0.008$).
4. **Two field-wide confounders:** Despite EV-depleted FBS, 37 detected CellChatDB ligands matching the 642-symbol experimental bovine serum catalog inflate EV ranks (mean 0.66 vs 0.20 in cells), disappearing in serum-free surgical lung explants (32 detected endogenous orthologs, mean 0.39 vs 0.49). Across the Rodrigues MDA-MB-231 panel, proteome PC1 (42.0% variance across all 878 genes; 41.5% across 862 non-marker genes) tracks 16 canonical core-EV markers ($r = +0.90$; non-marker $r = +0.89$), while apparent brain-tropic DE genes collapse from 81 (naive 18-run test) to 8 (marker-adjusted) to 0 (6-subline means) and brain-tropic EVChat $Z$ yields 0/656 BH discoveries across all three models.
5. **Tumor macrophage selectivity, primary T-cell EV dendritic-cell targeting, and frozen-reference portability:** Comparing 56 distinct Hoshino tumor EV lines against 11 non-tumor senders (adjusted for core-EV marker abundance; $\rho = +0.994$ when collapsed to 8 distinct non-tumor sources) reverses endothelial polarity and reveals macrophage/phagocyte enrichment (CNS macrophages $+3.07$, microglia $+2.04$, Kupffer $+2.10$), mirrored in 14 paired serum-free LUAD surgical explants (elicited macrophages $d_z = +0.64$, 12/14 patients) and LUAD TME lymphocyte/DC shifts ($\rho = +0.953$ between unadjusted and core-EV-adjusted contrasts across 47 lung TME cell types). Primary human T-cell EVs from the Hu cohort invert this solid-tumor pattern toward professional antigen-presenting cells (cDC docking $Z = +6.60$ in both fixed and refitted 7-run calibrations; $+7.21$ $Z$ units [$+10.72$ vs $+3.51$, $p = 0.049$] and $3.7$-fold higher uncentered docking availability [$p = 0.037$] upon TCR activation across 7 marker-positive runs; $+4.88$ $Z$ units [$p = 0.20$] across all 8 runs). A locked frozen-reference scorer (`evchat_score_new_sample` / `04_score_new_sample.py`) scores single newly acquired EV proteomes with strict batch-invariance ($|\Delta Z| < 10^{-14}$) and high out-of-cohort agreement ($\rho = +0.94$ in bladder), while EVChat correlates strongly with a deduplicated degree-balanced ligand baseline ($\rho = +0.92$ vs $A$, $\rho = +0.85$ vs $Z$).

---

## Public Datasets and Reference Resources

Cohort names below match Table 4 and Supporting Information of the manuscript.

| Cohort / Resource | Public Accession | Biological System & Design | Separation / Notes | Primary Citation |
| :--- | :--- | :--- | :--- | :--- |
| **Lourenço bladder carcinoma panel** | `PXD071837` | 6 bladder carcinoma lines (253J, J82, RT112, SW780, T24, UMUC3); EV vs whole cell, 36 runs | dUC (EV-depleted FBS); 2-unique-peptide & 2-PSM/completeness source rule | Lourenço et al., *Cell Commun Signal* 2026 |
| **Heck colorectal carcinoma panel** | `PXD037651` | 3 colorectal lines (HCT116, HT-29, SW620); EV vs whole cell, 18 runs | dUC (EV-depleted FBS); High confidence, non-contaminant | Heck et al., *Proteomes* 2023 |
| **Blöchl SEC-purified AML panel** | `PXD061404` | MOLM-14 SEC EVs, parent suspension cells, and unfractionated CM (9 runs) | Size-exclusion chromatography (SEC) | Blöchl et al., *J Extracell Vesicles* 2025 |
| **Rodrigues organotropic breast panel** | `PXD015210` | MDA-MB-231 parental + 5 organotropic sublines (831, 231BR, 4173, 4175, 1833; 18 runs) | dUC; core-EV PC1 & subline replication check | Rodrigues et al., *Nat Cell Biol* 2019 |
| **Hoshino multi-tumor & surgical explants** | `PXD018301` | 108 EV line profiles collapsed to 56 tumor + 11 non-tumor lines; 14 paired LUAD/normal surgical explants; 18 plasma EVs (16 tested) | dUC; surgical lung explants conditioned in serum-free RPMI | Hoshino et al., *Cell* 2020 |
| **Hu primary human T-cell EV cohort** | `PXD075986` | Primary human anti-CD3/CD28+IL-2 activated vs non-activated T-cell EVs (7 marker-positive / 8 human runs) | dUC; human proteome search & marker QC verified | Hu et al., *Cancer Cell* 2026 |
| **CELLxGENE Census recipient atlas** | `2025-11-08` | 2,113 healthy tissue-cell groups (656 cell types) & 3,953 disease/TME groups (47 LUAD lung TME types) | Primary human tissue cells ($\ge 100$ cells/group, capped at 300) | CZI Single-Cell Biology, 2025 |
| **CellChatDB v2 interactions** | `jinworks/CellChat` | Curated secreted signaling, cell--cell contact, and ECM--receptor complexes | Human protein-mediated LR pairs | Jin et al., *Nat Commun* 2021 / *Nat Protoc* 2025 |
| **Morales-Sanfrutos bovine catalog** | `PXD062547` (`PMC12992123`) | 642 experimentally assigned bovine serum homolog symbols | Species-resolved serum carryover exclusion | Morales-Sanfrutos et al., *Nat Cell Biol* 2026 |
| **UniProtKB human topology** | `9606` reviewed | Transmembrane spans and GPI-anchor annotations | Membrane-anchored ligand restriction (144 pairs) | UniProt Consortium |

---

## Repository Structure

```text
code-deposit/
├── README.md
├── LICENSE
├── environment.yml
├── requirements.txt
├── Makefile
├── run_all.sh
├── src/
│   ├── __init__.py
│   ├── paths.py              # EV_DATA_DIR / DATA_CACHE path resolution (defaults to ./data)
│   ├── evtropism.py          # Cohort loaders, exact-Z/S/A, degree-balanced baseline & frozen-reference scorer
│   ├── controls.py           # Depth thinning, common genes, receptor-slot null, PC1, subline resampling
│   ├── report_utils.py       # Notebook matrix/contrast alignment and BH family-preservation safeguards
│   ├── figures_workflow.py   # Vector Figure 1 & Graphical Abstract generator
│   └── figures_results.py    # Vector Figures 2-6 & replication figure generator
├── tests/
│   └── test_evchat_core.py   # Exact-Z enumeration, negation symmetry, frozen portability & baseline unit tests
├── scripts/
│   ├── 00_download_data.py   # Fetch PRIDE/Europe PMC/CELLxGENE/CellChatDB/UniProt + SHA-256 checks
│   ├── 01_preprocess.py      # Build recipient atlas, parse topology/LR tables, write sample & filter ledgers
│   ├── 02_analyze.py         # Run primary, control, confounder, TME, T-cell EV, baseline & portability analyses
│   ├── 03_make_figures_tables.py  # Produce Figures 1-6, Graphical Abstract, and Tables S1-S17
│   └── 04_score_new_sample.py     # Score a single new EV proteome TSV/CSV against frozen_reference_calibration.npz
└── notebooks/
    ├── 00_index.Rmd                          # Master Study Index, Math Model, Inventory & Crosswalk
    ├── 00_index.html
    ├── 01_data_loading_and_qc.Rmd            # Raw File Audit, Contrast Pairs, QC Rules & Atlas Provenance
    ├── 01_data_loading_and_qc.html
    ├── 02_paired_compartment_divergence.Rmd  # Closed-Form Z, Bladder, Colorectal & SEC AML Divergence
    ├── 02_paired_compartment_divergence.html
    ├── 03_tme_macrophages_and_tcell_evs.Rmd  # Tumor Macrophages, LUAD TME, Explants & Primary T-Cell EVs
    ├── 03_tme_macrophages_and_tcell_evs.html
    ├── 04_depth_topology_and_nulls.Rmd       # Depth Thinning, 499-Draw Nulls, Topology & Decomposition
    ├── 04_depth_topology_and_nulls.html
    ├── 05_serum_core_ev_confounders.Rmd      # Bovine Serum Carryover, Core-EV PC1 & Series Conclusions
    └── 05_serum_core_ev_confounders.html
```

---

## Installation

### Conda (recommended, Python + R environment)

```bash
conda env create -f environment.yml
conda activate ev-proteome-communication
```

### Python-only dependencies (`pip`)

```bash
pip install -r requirements.txt
```

R packages required for knitting the `notebooks/0[0-5]_*.Rmd` report series: `rmarkdown`, `knitr`, `reticulate`, `kableExtra`, `ggplot2`, `patchwork`, `readr`, `dplyr`, `tidyr`, `scales`, `forcats`.

---

## Step-by-Step Reproduction

All scripts resolve input files from `EV_DATA_DIR` (or `--data-dir`, defaulting to `./data`), write tables to `./results`, and write figures to `./figures`. To point to an existing local data cache without copying files, set `EV_DATA_DIR=/path/to/cache` (and `DATA_CACHE=/path/to/cache` when knitting the R Markdown report).

### 1. Download or verify public datasets

```bash
python3 scripts/00_download_data.py --data-dir ./data
# Or verify checksums of already downloaded files:
python3 scripts/00_download_data.py --data-dir ./data --check-existing
```

### 2. Preprocess cohorts and build/verify recipient reference

```bash
python3 scripts/01_preprocess.py --data-dir ./data --results-dir ./results
```

### 3. Run full statistical analysis and sensitivity controls

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python3 scripts/02_analyze.py --data-dir ./data --results-dir ./results
```

*(Pass `--n-perm 499` for full within-class receptor-slot randomization, or `--fast` for a quick smoke check with 49 permutations.)*

### 4. Score a single new EV mass-spectrometry proteome against the frozen reference

```bash
python3 scripts/04_score_new_sample.py \
  --input ./results/example_single_ev_proteome.tsv \
  --calibration ./results/frozen_reference_calibration.npz \
  --output ./results/example_single_ev_scores.csv
```

### 5. Generate publication figures and supplementary tables

```bash
python3 scripts/03_make_figures_tables.py --results-dir ./results --figures-dir ./figures
python3 scripts/06_tiered_bovine_sensitivity.py
python3 scripts/07_jev_figs1to5_analyses.py
python3 scripts/08_build_jev_figs1to5.py
python3 scripts/09_jev_figs6to7_analyses.py
python3 scripts/10_build_jev_figs6to7.py --width-mode binary   # or --width-mode scaled
```

### 6. Run full unit test suite (51 tests) and knit the interactive EDA report series

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 pytest -v
Rscript -e "Sys.setenv(DATA_CACHE='./data', EV_RESULTS_DIR='./results', EV_FIGURES_DIR='./figures', EV_CODE_ROOT='.'); for (f in sort(list.files('eda', pattern='^0[0-5]_.*\\\\.Rmd$', full.names=TRUE))) rmarkdown::render(f, quiet=TRUE, envir=new.env(parent=globalenv()))"
```

### One-command pipeline

```bash
./run_all.sh
# or:
make all
```

---

## Citation

If you use this code or derived compatibility tables, please cite:

> Asiaee A, Long JP, Pua HH. *Mapping Extracellular Vesicle Communication Across Human Single-Cell Atlases with EVChat*. bioRxiv preprint doi:10.64898/2026.12.08.772438 (2026).

Code is released under the MIT License (`LICENSE`).
