#!/usr/bin/env python
"""Download a small, fixed CT sample from The Cancer Imaging Archive (TCIA).

``cptac``  whole CT studies from CPTAC-LUAD, several per scanner maker.
``phi``    the CT series of Pseudo-PHI-DICOM-Data: real scans whose headers TCIA filled
           with made-up patient details, for testing de-identification.

Both are CC BY 4.0. The images go to a gitignored folder; the list of series that was
used is written to ``configs/``.
"""

from __future__ import annotations

import argparse
import io
import json
import random
import time
import urllib.parse
import urllib.request
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

API = "https://services.cancerimagingarchive.net/nbia-api/services/v1"
COLLECTIONS = {"cptac": "CPTAC-LUAD", "phi": "Pseudo-PHI-DICOM-Data"}
LICENCE = "Creative Commons Attribution 4.0 International License"


def get(path: str, **params: str) -> bytes:
    url = f"{API}/{path}?{urllib.parse.urlencode(params)}"
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=300) as response:
                return response.read()
        except OSError:
            if attempt == 3:
                raise
            time.sleep(5 * (attempt + 1))
    raise AssertionError("unreachable")


def choose_studies(series: list[dict], per_maker: int, max_mb: float, seed: int) -> list[dict]:
    """Random whole CT studies per scanner maker, one per patient, under a size limit.

    Nothing about image geometry or quality is looked at, so scouts, reformats and
    broken series arrive as they are in the archive.
    """

    studies: dict[str, list[dict]] = defaultdict(list)
    for item in series:
        studies[item["StudyInstanceUID"]].append(item)
    by_maker: dict[str, list[list[dict]]] = defaultdict(list)
    for uid in sorted(studies):
        study = studies[uid]
        if 2 <= len(study) and sum(s["FileSize"] for s in study) <= max_mb * 1e6:
            by_maker[(study[0].get("Manufacturer") or "unknown").upper()].append(study)
    rng = random.Random(seed)
    chosen: list[dict] = []
    for maker in sorted(by_maker):
        patients: set[str] = set()
        for study in rng.sample(by_maker[maker], len(by_maker[maker])):
            if len(patients) == per_maker:
                break
            if study[0]["PatientID"] not in patients:
                patients.add(study[0]["PatientID"])
                chosen.extend(study)
    return chosen


def download(item: dict, out: Path) -> None:
    """Unpack one series into its own folder, keeping only the DICOM files."""

    target = out / item["PatientID"] / item["SeriesInstanceUID"]
    if target.is_dir() and len(list(target.glob("*.dcm"))) == item["ImageCount"]:
        return
    target.mkdir(parents=True, exist_ok=True)
    data = get("getImage", SeriesInstanceUID=item["SeriesInstanceUID"])
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        for name in archive.namelist():
            if name.lower().endswith(".dcm"):
                (target / Path(name).name).write_bytes(archive.read(name))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sample", choices=sorted(COLLECTIONS))
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--per-maker", type=int, default=3)
    parser.add_argument("--max-study-mb", type=float, default=200)
    parser.add_argument("--seed", type=int, default=20240101)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    listing = Path("configs") / f"tcia_{args.sample}.json"
    if listing.exists():
        chosen = json.loads(listing.read_text())["series"]
    else:
        found = json.loads(get("getSeries", Collection=COLLECTIONS[args.sample], Modality="CT"))
        found = [s for s in found if s["LicenseName"] == LICENCE]
        if args.sample == "cptac":
            found = choose_studies(found, args.per_maker, args.max_study_mb, args.seed)
        keys = ("PatientID", "StudyInstanceUID", "SeriesInstanceUID", "Manufacturer")
        keys += ("SeriesDescription", "ImageCount", "FileSize")
        chosen = [{k: s.get(k) for k in keys} for s in found]
    size = sum(s["FileSize"] for s in chosen) / 1e6
    patients = len({s["PatientID"] for s in chosen})
    print(f"{len(chosen)} series, {patients} patients, {size:.0f} MB")
    if args.dry_run:
        for s in chosen:
            print(s["Manufacturer"], s["PatientID"], s["ImageCount"], s["SeriesDescription"])
        return
    header = {"collection": COLLECTIONS[args.sample], "licence": LICENCE}
    listing.write_text(json.dumps({**header, "series": chosen}, indent=2) + "\n")
    out = args.out or Path("data") / "tcia" / args.sample
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda s: download(s, out), chosen))
    print(f"downloaded to {out}")


if __name__ == "__main__":
    main()
