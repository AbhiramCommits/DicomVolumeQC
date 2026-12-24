#!/usr/bin/env python
"""Score de-identification on TCIA's Pseudo-PHI scans.

The collection holds each scan twice: once with made-up patient details planted in the
headers, once as cleaned by TCIA's curators. Every planted value the curators changed is
a value that has to go, which gives an answer key this project did not write.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import pydicom

# What reading and measuring a CT volume needs; none of it may change.
KEEP = """ImageOrientationPatient ImagePositionPatient PixelSpacing SliceThickness Rows Columns
RescaleSlope RescaleIntercept RescaleType PixelPaddingValue PixelRepresentation BitsStored
KVP ConvolutionKernel GantryDetectorTilt PatientPosition ImageType Modality Manufacturer
ManufacturerModelName InstanceNumber WindowCenter WindowWidth SpacingBetweenSlices""".split()
NOT_TEXT = {"SQ", "OB", "OW", "OF", "UN", "US", "SS", "UL", "SL", "FL", "FD", "AT", "DS", "IS"}


def values(ds: pydicom.Dataset, prefix: str = "") -> set[tuple[str, str, str]]:
    """Every text value as (path, VR, value)."""

    found = set()
    for element in ds:
        name = prefix + (element.keyword or str(element.tag))
        if element.VR == "SQ":
            for item in element.value:
                found |= values(item, name + ">")
        elif element.VR not in NOT_TEXT and str(element.value or "").strip():
            found.add((name, element.VR, str(element.value).strip()))
    return found


def read_series(root: Path) -> dict[tuple[str, int], list[pydicom.Dataset]]:
    """Series of a tree by (first file's maker and slice count, copy number)."""

    folders = defaultdict(list)
    for path in sorted(root.rglob("*.dcm")):
        folders[path.parent].append(pydicom.dcmread(path, stop_before_pixels=True))
    return folders


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("data/tcia/phi"))
    parser.add_argument("--deid", type=Path, default=Path("data/tcia_deid/phi"))
    parser.add_argument("--out", type=Path, default=Path("reports/tcia/phi/planted_score.json"))
    args = parser.parse_args()

    raw = read_series(args.raw)
    pairs = defaultdict(dict)
    for folder, slices in raw.items():
        kind = "curated" if folder.parent.name.startswith("Pseudo-PHI") else "planted"
        curated_name = str(slices[0].PatientID).startswith("Pseudo-PHI")
        assert (kind == "curated") == curated_name
        pairs[(slices[0].Manufacturer, len(slices))][kind] = slices
    assert all(set(pair) == {"curated", "planted"} for pair in pairs.values()), "unpaired scan"

    ours = defaultdict(set)
    changed_keep = defaultdict(int)
    cleaned = defaultdict(list)
    for slices in read_series(args.deid).values():
        cleaned[(slices[0].Manufacturer, len(slices))].append(slices)
    for key, copies in cleaned.items():
        for slices in copies:
            for ds in slices:
                ours[key] |= {value for _, _, value in values(ds)}

    def position(ds: pydicom.Dataset) -> tuple:
        return (int(ds.InstanceNumber or 0), str(ds.ImagePositionPatient))

    planted_total: dict[str, set] = defaultdict(set)
    left: dict[str, set] = defaultdict(set)
    for key, pair in pairs.items():
        key_values = set().union(*(values(ds) for ds in pair["curated"]))
        for name, vr, value in set().union(*(values(ds) for ds in pair["planted"])):
            if (name, vr, value) in key_values:
                continue
            group = {"UI": "UIDs", "DA": "dates", "DT": "dates", "TM": "times"}.get(vr, "text")
            planted_total[group].add((name, value))
            if value in ours[key]:
                left[group].add((name, value))
        originals = {
            tuple(str(ds.get(tag, "")) for tag in KEEP)
            for slices in pair.values()
            for ds in sorted(slices, key=position)
        }
        for slices in cleaned[key]:
            for ds in slices:
                if tuple(str(ds.get(tag, "")) for tag in KEEP) not in originals:
                    changed_keep[str(key)] += 1
    result = {
        "scans": len(pairs),
        "planted_values": {g: len(v) for g, v in sorted(planted_total.items())},
        "still_present": {g: len(left[g]) for g in sorted(planted_total)},
        "still_present_tags": sorted({name for v in left.values() for name, _ in v}),
        "slices_with_changed_technical_tags": dict(changed_keep),
        "technical_tags_checked": KEEP,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "technical_tags_checked"}, indent=1))


if __name__ == "__main__":
    main()
