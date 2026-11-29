"""Centralized path resolution for EV proteome communication analyses.

All input paths default to relative subdirectories under ``EV_DATA_DIR`` (or
``DATA_CACHE``, defaulting to ``./data``). Local testing against pre-cached
datasets can pass ``EV_DATA_DIR`` (and optional component overrides such as
``EV_RAW_PAIRED_DIR``, ``EV_PROCESSED_DIR``, ``EV_REFERENCE_DIR``,
``EV_RODRIGUES_DIR``, ``EV_TCELL_DIR``, or ``EV_AUX_DIR``) via environment
variables without modifying any code.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


REPO_ROOT = Path(__file__).resolve().parents[1]


def _env_path(keys: Iterable[str]) -> Path | None:
    for k in keys:
        val = os.environ.get(k, "").strip()
        if val:
            return Path(val)
    return None


def _first_existing(candidates: Iterable[Path]) -> Path:
    cands = list(candidates)
    for p in cands:
        if p.exists():
            return p
    return cands[0]


@dataclass(frozen=True)
class ProjectPaths:
    """Resolved input and output directories for the pipeline."""

    data_dir: Path
    results_dir: Path
    figures_dir: Path
    metadata_dir: Path

    @classmethod
    def from_env(
        cls,
        data_dir: str | Path | None = None,
        results_dir: str | Path | None = None,
        figures_dir: str | Path | None = None,
    ) -> "ProjectPaths":
        dd = Path(data_dir) if data_dir else (_env_path(["EV_DATA_DIR", "DATA_CACHE"]) or (REPO_ROOT / "data"))
        rd = Path(results_dir) if results_dir else (_env_path(["EV_RESULTS_DIR"]) or (REPO_ROOT / "results"))
        fd = Path(figures_dir) if figures_dir else (_env_path(["EV_FIGURES_DIR"]) or (REPO_ROOT / "figures"))
        md = REPO_ROOT / "metadata"
        return cls(data_dir=dd, results_dir=rd, figures_dir=fd, metadata_dir=md)

    @property
    def raw_paired_dir(self) -> Path:
        override = _env_path(["EV_RAW_PAIRED_DIR"])
        if override is not None:
            return override
        return _first_existing([self.data_dir / "raw" / "paired", self.data_dir / "paired"])

    @property
    def processed_dir(self) -> Path:
        override = _env_path(["EV_PROCESSED_DIR"])
        if override is not None:
            return override
        return self.data_dir / "processed"

    @property
    def reference_dir(self) -> Path:
        override = _env_path(["EV_REFERENCE_DIR"])
        if override is not None:
            return override
        return _first_existing([self.data_dir / "reference", self.results_dir / "reference"])

    @property
    def rodrigues_dir(self) -> Path:
        override = _env_path(["EV_RODRIGUES_DIR"])
        if override is not None:
            return override
        return _first_existing([
            self.data_dir / "raw" / "rodrigues2019",
            self.data_dir / "rodrigues2019",
        ])

    @property
    def tcell_dir(self) -> Path:
        override = _env_path(["EV_TCELL_DIR"])
        if override is not None:
            return override
        return _first_existing([
            self.data_dir / "raw" / "PXD075986",
            self.data_dir / "PXD075986",
        ])

    @property
    def hoshino_raw_dir(self) -> Path:
        override = _env_path(["EV_HOSHINO_RAW_DIR"])
        if override is not None:
            return override
        return _first_existing([
            self.data_dir / "raw" / "proteomics" / "pride",
            self.data_dir / "raw" / "PXD018301",
            self.data_dir / "PXD018301",
        ])

    @property
    def aux_dir(self) -> Path:
        override = _env_path(["EV_AUX_DIR"])
        if override is not None:
            return override
        return self.data_dir

    def lourenco_xlsx(self) -> Path:
        return self.raw_paired_dir / "lourenco" / "Results.xlsx"

    def heck_files(self) -> tuple[Path, Path]:
        return (
            self.raw_paired_dir / "heck" / "Table S1.xlsx",
            self.raw_paired_dir / "heck" / "Table S2.xlsx",
        )

    def blochl_files(self) -> tuple[Path, Path, Path]:
        bdir = self.raw_paired_dir / "blochl"
        return (
            bdir / "Enrichment_proteinGroups.txt",
            bdir / "Enrichment_Proteingroup_log2_mediancorrected.csv",
            bdir / "Enrichment_identifiers_inclContaminants.csv",
        )

    def rodrigues_xlsx(self) -> Path:
        return self.rodrigues_dir / "LFQvaluesforMDAorganotropicexosomes.xlsx"

    def hu_tcell_xlsx(self) -> Path:
        return self.tcell_dir / "MS238258LUM_Mengying_Lyden.xlsx"

    def hoshino_area_matrix(self) -> Path:
        return self.processed_dir / "ev_proteome_hoshino2020_human_area_matrix.csv.gz"

    def hoshino_sample_index(self) -> Path:
        return self.processed_dir / "ev_proteome_hoshino2020_human_sample_index.csv"

    def hoshino_raw_xlsx(self) -> Path:
        return self.hoshino_raw_dir / "PXD018301_Human512Reports.xlsx"

    def cellchat_lr_csv(self) -> Path:
        return self.processed_dir / "cellchatdb_human_lr_tidy.csv"

    def uniprot_topology_tsv(self) -> Path:
        return self.processed_dir / "uniprot_topology_human.tsv"

    def census_ref_matrix(self) -> Path:
        return self.reference_dir / "census_reference_log1p.csv.gz"

    def census_ref_groups(self) -> Path:
        return self.reference_dir / "census_reference_groups.csv"

    def morales_csv(self) -> Path:
        return _first_existing([
            self.aux_dir / "morales_exposure.csv",
            self.processed_dir / "morales_exposure.csv",
            self.data_dir / "metadata" / "morales_exposure.csv",
            self.metadata_dir / "morales_exposure.csv",
        ])

    def hoshino_sender_annotation(self) -> Path:
        return _first_existing([
            self.aux_dir / "hoshino_sender_annotation.csv",
            self.metadata_dir / "hoshino_sender_annotation.csv",
        ])
