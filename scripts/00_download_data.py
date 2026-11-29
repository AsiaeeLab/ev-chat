#!/usr/bin/env python3
"""Download and verify public proteomic, interaction, and single-cell reference datasets.

Usage:
  python3 scripts/00_download_data.py --data-dir ./data
  python3 scripts/00_download_data.py --data-dir ./data --check-existing
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import zipfile
from pathlib import Path

import requests

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
from src.paths import ProjectPaths  # noqa: E402


MANIFEST = [
    {
        "cohort": "Lourenco bladder carcinoma panel",
        "accession": "PXD071837",
        "relpath": "raw/paired/lourenco/Results.xlsx",
        "urls": ["https://ftp.pride.ebi.ac.uk/pride/data/archive/2026/06/PXD071837/Results.xlsx"],
        "pride_project": "PXD071837",
        "pride_match": "Results.xlsx",
        "sha256": "028785c731ce3508930f3cfdfcf124a2475886258e5cbeb0d330878a28691af8",
    },
    {
        "cohort": "Heck colorectal carcinoma panel (cell)",
        "accession": "PXD037651",
        "relpath": "raw/paired/heck/Table S1.xlsx",
        "epmc_pmcid": "PMC9844407",
        "epmc_member": "Table S1.xlsx",
        "sha256": "3754646fac5223e84cc47a05758c33c6d2baf06711ff2d84dde1c3299316933d",
    },
    {
        "cohort": "Heck colorectal carcinoma panel (sEV)",
        "accession": "PXD037651",
        "relpath": "raw/paired/heck/Table S2.xlsx",
        "epmc_pmcid": "PMC9844407",
        "epmc_member": "Table S2.xlsx",
        "sha256": "b5559a76faf8f1b2091249537df643e7e3f785b6fe9de717cc8e281e116137cb",
    },
    {
        "cohort": "Blochl SEC-purified AML panel (log2 matrix)",
        "accession": "PXD061404",
        "relpath": "raw/paired/blochl/Enrichment_Proteingroup_log2_mediancorrected.csv",
        "urls": ["https://ftp.pride.ebi.ac.uk/pride/data/archive/2025/09/PXD061404/Enrichment_Proteingroup_log2_mediancorrected.csv"],
        "pride_project": "PXD061404",
        "pride_match": "Enrichment_Proteingroup_log2_mediancorrected.csv",
        "sha256": "980174617e0f9fba617818f8abc097b9f714f8a61b8dc9a503de01e17cccb7cb",
    },
    {
        "cohort": "Blochl SEC-purified AML panel (MaxQuant)",
        "accession": "PXD061404",
        "relpath": "raw/paired/blochl/Enrichment_proteinGroups.txt",
        "urls": ["https://ftp.pride.ebi.ac.uk/pride/data/archive/2025/09/PXD061404/Enrichment_proteinGroups.txt"],
        "pride_project": "PXD061404",
        "pride_match": "Enrichment_proteinGroups.txt",
        "sha256": "f7ba307236bd697501e73393b2ed835474456abfa239992d9bdcaf552326bbe8",
    },
    {
        "cohort": "Blochl SEC-purified AML panel (identifiers)",
        "accession": "PXD061404",
        "relpath": "raw/paired/blochl/Enrichment_identifiers_inclContaminants.csv",
        "urls": ["https://ftp.pride.ebi.ac.uk/pride/data/archive/2025/09/PXD061404/Enrichment_identifiers_inclContaminants.csv"],
        "pride_project": "PXD061404",
        "pride_match": "Enrichment_identifiers_inclContaminants.csv",
        "sha256": "40dea663400abdedd8a28715d861798ad504bc970f69fdec36871733b8becf0a",
    },
    {
        "cohort": "Rodrigues organotropic breast panel",
        "accession": "PXD015210",
        "relpath": "raw/rodrigues2019/LFQvaluesforMDAorganotropicexosomes.xlsx",
        "pride_project": "PXD015210",
        "pride_match": "LFQvaluesforMDAorganotropicexosomes.xlsx",
        "sha256": "59ae1b0f8b8e7b5e5b0de4272568ce39a4f3e10ea1277ec017d38c96068ff8dc",
    },
    {
        "cohort": "Hoshino multi-tumor & surgical explants",
        "accession": "PXD018301",
        "relpath": "raw/proteomics/pride/PXD018301_Human512Reports.xlsx",
        "urls": ["https://ftp.pride.ebi.ac.uk/pride/data/archive/2020/08/PXD018301/PXD018301_Human512Reports.xlsx"],
        "pride_project": "PXD018301",
        "pride_match": "Human512Reports.xlsx",
        "sha256": "e0efd89162df7e8e46301e35115ce2514318570b1c462eebcba902f4c859d16f",
    },
    {
        "cohort": "Hu primary human T-cell EV cohort",
        "accession": "PXD075986",
        "relpath": "raw/PXD075986/MS238258LUM_Mengying_Lyden.xlsx",
        "pride_project": "PXD075986",
        "pride_match": "MS238258LUM_Mengying_Lyden.xlsx",
        "sha256": "8763e32f24e30b5fd3866bb28b0d3184f95fd8365af08d7d31fa5488b4fac014",
    },
    {
        "cohort": "CellChatDB human database",
        "accession": "jinworks/CellChat",
        "relpath": "raw/lr_db/CellChatDB.human.rda",
        "urls": ["https://raw.githubusercontent.com/jinworks/CellChat/main/data/CellChatDB.human.rda"],
        "sha256": None,
    },
    {
        "cohort": "UniProtKB human reviewed proteome",
        "accession": "UP000005640",
        "relpath": "raw/uniprot/uniprot_reviewed_9606.tsv.gz",
        "urls": [
            "https://rest.uniprot.org/uniprotkb/stream?query=(reviewed:true)%20AND%20(organism_id:9606)&fields=accession,id,protein_name,gene_primary,gene_names,organism_id,length,ft_transmem,ft_topo_dom,ft_signal,ft_lipid,cc_subcellular_location,go_c,keyword,protein_existence&format=tsv&compressed=true"
        ],
        "sha256": None,
    },
    {
        "cohort": "Morales-Sanfrutos bovine serum reference",
        "accession": "PXD062547 / PMC12992123",
        "relpath": "raw/morales2026/PMC12992123_suppl.zip",
        "epmc_pmcid": "PMC12992123",
        "sha256": None,
    },
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_path(paths: ProjectPaths, relpath: str) -> Path:
    if relpath.startswith("raw/paired/"):
        sub = relpath[len("raw/paired/"):]
        return paths.raw_paired_dir / sub
    if relpath.startswith("raw/rodrigues2019/"):
        sub = relpath[len("raw/rodrigues2019/"):]
        return paths.rodrigues_dir / sub
    if relpath.startswith("raw/PXD075986/"):
        sub = relpath[len("raw/PXD075986/"):]
        return paths.tcell_dir / sub
    if relpath.startswith("raw/proteomics/pride/"):
        sub = relpath[len("raw/proteomics/pride/"):]
        return paths.hoshino_raw_dir / sub
    return paths.data_dir / relpath


def pride_file_url(project: str, match_name: str) -> str | None:
    api = f"https://www.ebi.ac.uk/pride/ws/archive/v2/projects/{project}/files"
    resp = requests.get(api, timeout=30)
    resp.raise_for_status()
    for item in resp.json():
        fname = item.get("fileName", "")
        if match_name in fname:
            for loc in item.get("publicFileLocations", []):
                val = loc.get("value", "")
                if val.startswith("ftp://"):
                    return val.replace("ftp://", "https://", 1)
                if val.startswith("http"):
                    return val
    return None


def download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, stream=True, timeout=120) as resp:
        resp.raise_for_status()
        with tmp.open("wb") as fh:
            for chunk in resp.iter_content(chunk_size=1 << 20):
                if chunk:
                    fh.write(chunk)
    tmp.replace(dest)


def download_epmc_suppl(pmcid: str, dest: Path, member: str | None = None) -> None:
    url = f"https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/supplementaryFiles"
    zip_dest = dest if member is None else dest.parent / f"{pmcid}_suppl.zip"
    if not zip_dest.exists():
        download_file(url, zip_dest)
    if member is not None:
        with zipfile.ZipFile(zip_dest) as zf:
            matches = [n for n in zf.namelist() if Path(n).name == member]
            if not matches:
                raise FileNotFoundError(f"{member} not found in {zip_dest}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(matches[0]) as src, dest.open("wb") as dst:
                dst.write(src.read())


def check_existing(paths: ProjectPaths) -> int:
    ok_count, miss_count, mismatch_count = 0, 0, 0
    derived_checks = [
        ("CellChatDB tidy pairs", "processed", paths.cellchat_lr_csv(), "00503fe410a65147ca2daee2eda6f1c405d5ac573753eeb1a37eb246bd35ccb3"),
        ("UniProt human topology", "processed", paths.uniprot_topology_tsv(), "995f7019d7d496e93ef395568f8cd7f355b9ec7ed20dab0f332958c7656ae197"),
        ("Morales bovine catalog", "metadata", paths.morales_csv(), "0589c881a4cb617b09cbc2f88277e5f02f87286fe8e1e979c99e6d7bc60d2509"),
        ("Hoshino sender map", "metadata", paths.hoshino_sender_annotation(), "66d63048248c2e8183ac024d38c6f2ae1d33c0413368336eaa3b15126e31f5cf"),
        ("CELLxGENE Census matrix", "2025-11-08", paths.census_ref_matrix(), "68860fcb18e9608c6992ea06f6698779da96e391cfbdba95d64babb15a96fc1b"),
        ("CELLxGENE Census groups", "2025-11-08", paths.census_ref_groups(), "dc9fc4573a2e481c583ca51adb43062092b9beff27c64ed6f4572d36805c50d9"),
    ]
    print(f"{'Cohort / Artifact':44s} {'Accession':20s} {'Status':14s} {'SHA-256 (prefix)'}")
    print("-" * 96)
    for item in MANIFEST:
        p = resolve_path(paths, item["relpath"])
        if not p.exists():
            # Hoshino raw Excel / Morales zip may be satisfied by verified extracted tables
            if item["accession"] == "PXD018301" and paths.hoshino_area_matrix().exists():
                p = paths.hoshino_area_matrix()
                status = "PRESENT(proc)"
                digest = sha256_file(p)[:12]
                ok_count += 1
            elif item["accession"].startswith("PXD062547") and paths.morales_csv().exists():
                p = paths.morales_csv()
                status = "PRESENT(proc)"
                digest = sha256_file(p)[:12]
                ok_count += 1
            else:
                status = "MISSING"
                digest = "-"
                miss_count += 1
        else:
            digest_full = sha256_file(p)
            digest = digest_full[:12]
            exp = item.get("sha256")
            if exp and not digest_full.startswith(exp):
                status = "SHA_MISMATCH"
                mismatch_count += 1
            else:
                status = "VERIFIED" if exp else "PRESENT"
                ok_count += 1
        print(f"{item['cohort']:44s} {item['accession']:20s} {status:14s} {digest}")

    for label, acc, p, exp in derived_checks:
        if not p.exists():
            status = "MISSING"
            digest = "-"
            miss_count += 1
        else:
            digest_full = sha256_file(p)
            digest = digest_full[:12]
            if exp and not digest_full.startswith(exp):
                status = "SHA_MISMATCH"
                mismatch_count += 1
            else:
                status = "VERIFIED"
                ok_count += 1
        print(f"{label:44s} {acc:20s} {status:14s} {digest}")

    print(f"\nSummary: {ok_count} present/verified, {miss_count} missing, {mismatch_count} checksum mismatches.")
    return 0 if (miss_count == 0 and mismatch_count == 0) else 1


def download_all(paths: ProjectPaths) -> None:
    for item in MANIFEST:
        dest = resolve_path(paths, item["relpath"])
        if dest.exists():
            print(f"[skip] {dest.name} already present")
            continue
        print(f"[fetch] {item['cohort']} ({item['accession']}) -> {dest.name}")
        if "epmc_pmcid" in item:
            download_epmc_suppl(item["epmc_pmcid"], dest, member=item.get("epmc_member"))
        else:
            urls = list(item.get("urls", []))
            if "pride_project" in item:
                try:
                    api_url = pride_file_url(item["pride_project"], item["pride_match"])
                    if api_url and api_url not in urls:
                        urls.insert(0, api_url)
                except Exception as exc:
                    print(f"  PRIDE API lookup warning: {exc}")
            last_err = None
            for u in urls:
                try:
                    download_file(u, dest)
                    last_err = None
                    break
                except Exception as exc:
                    last_err = exc
            if last_err is not None:
                raise RuntimeError(f"Failed downloading {item['cohort']}: {last_err}")
        if item.get("sha256"):
            got = sha256_file(dest)
            if got != item["sha256"]:
                raise ValueError(f"SHA-256 mismatch for {dest.name}: expected {item['sha256']}, got {got}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", default=None, help="Root data cache directory (default: EV_DATA_DIR or ./data)")
    ap.add_argument("--check-existing", action="store_true", help="Verify cached files and SHA-256 checksums only")
    args = ap.parse_args()
    paths = ProjectPaths.from_env(data_dir=args.data_dir)
    if args.check_existing:
        return check_existing(paths)
    download_all(paths)
    return check_existing(paths)


if __name__ == "__main__":
    raise SystemExit(main())
