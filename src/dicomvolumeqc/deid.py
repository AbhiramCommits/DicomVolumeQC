"""PHI de-identification with deterministic pseudonyms and a crosswalk."""

from __future__ import annotations

import csv
import shutil
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import pydicom
from pydicom.dataset import Dataset

from dicomvolumeqc.errors import DeidError
from dicomvolumeqc.phi_audit import (
    FILE_META_REMOVED,
    PHI_TAGS,
    UID_REMAP_TAGS,
    Leak,
    collect_names,
    collect_patient_ids,
    element_values,
    is_dicom_candidate,
    is_instance_uid,
    iter_files,
    needs_removal,
    patient_pseudonym,
    scan_corpus,
    scan_for_phi,
    uid_pseudonym,
)

__all__ = [
    "DeidSummary",
    "Leak",
    "PHI_TAGS",
    "UID_REMAP_TAGS",
    "collect_names",
    "collect_patient_ids",
    "deidentify_dataset",
    "patient_pseudonym",
    "scan_corpus",
    "scan_for_phi",
    "uid_pseudonym",
]

DEID_METHOD = "dvqc-hmac-sha256-v1; PHI/private tags removed"


@dataclass
class DeidSummary:
    """Counts describing one de-identification run."""

    source: str
    destination: str
    crosswalk: str
    files_processed: int
    series_count: int
    patient_count: int
    tags_blanked: int
    tags_remapped: int
    private_tags_removed: int
    masks_copied: int

    def to_dict(self) -> dict[str, object]:
        return {
            "source": self.source,
            "destination": self.destination,
            "crosswalk": self.crosswalk,
            "files_processed": self.files_processed,
            "series_count": self.series_count,
            "patient_count": self.patient_count,
            "tags_blanked": self.tags_blanked,
            "tags_remapped": self.tags_remapped,
            "private_tags_removed": self.private_tags_removed,
            "masks_copied": self.masks_copied,
        }


_BLANK_VRS = {"AE", "AS", "CS", "DA", "DT", "LO", "LT", "PN", "SH", "ST", "TM", "UC", "UR", "UT"}


def _datasets(ds: Dataset) -> Iterator[Dataset]:
    """The dataset and every sequence item inside it."""
    yield ds
    for element in ds:
        if element.VR == "SQ":
            for item in element.value:
                yield from _datasets(item)


def _blank_phi(ds: Dataset) -> int:
    """Empty or delete everything the confidentiality profile lists, at every depth.

    Text and dates are emptied; sequences, numbers and binary values are deleted.
    """
    blanked = 0
    for level in list(_datasets(ds)):
        for element in list(level):
            if needs_removal(element) and element.VR not in _BLANK_VRS:
                del level[element.tag]
                blanked += 1
            elif needs_removal(element) or element.VR in ("DA", "DT"):
                if element_values(element):
                    element.value = ""
                    blanked += 1
    return blanked


def _remap_uids(ds: Dataset, salt: str, mapping: dict[tuple[str, str], str]) -> int:
    """Replace instance UIDs. Equal UIDs stay equal, so references keep working."""
    remapped = 0
    for element in ds.iterall():
        if not is_instance_uid(element):
            continue
        originals = element_values(element)
        if not originals:
            continue
        pseudonyms = [uid_pseudonym(original, salt) for original in originals]
        for original, pseudonym in zip(originals, pseudonyms, strict=True):
            mapping[(element.keyword, original)] = pseudonym
        element.value = pseudonyms if len(pseudonyms) > 1 else pseudonyms[0]
        remapped += len(pseudonyms)
    return remapped


def _safe_path(relative: Path, mapping: dict[tuple[str, str], str]) -> Path:
    """Swap identifiers used as folder or file names for their pseudonyms.

    Archives often name folders after the patient ID and the series UID.
    """
    names = {original: pseudonym for (_, original), pseudonym in mapping.items()}
    parts = []
    for part in relative.parts:
        stem, dot, suffix = part.partition(".nii") if ".nii" in part else (part, "", "")
        if stem.endswith(".dcm"):
            stem, dot, suffix = stem[:-4], ".dcm", ""
        for piece in [stem, *stem.split("_")]:
            if piece in names:
                stem = stem.replace(piece, names[piece])
        parts.append(stem + dot + suffix)
    return Path(*parts)


def _write_crosswalk(crosswalk_path: Path, mapping: dict[tuple[str, str], str]) -> None:
    crosswalk_path.parent.mkdir(parents=True, exist_ok=True)
    with crosswalk_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["entity", "original", "pseudonym"])
        for (entity, original), pseudonym in sorted(mapping.items()):
            if original:
                writer.writerow([entity, original, pseudonym])


def deidentify_dataset(
    src: str | Path,
    dst: str | Path,
    salt: str,
    crosswalk_path: str | Path,
) -> DeidSummary:
    """Copy and de-identify every DICOM file, preserving pixel bytes.

    The crosswalk maps originals to pseudonyms and is written outside the
    exported dataset; placing it inside ``dst`` is rejected.
    """
    if not salt:
        raise DeidError("de-identification salt must not be empty")
    source = Path(src)
    destination = Path(dst)
    crosswalk = Path(crosswalk_path)
    if not source.is_dir():
        raise DeidError(f"source directory does not exist: {source}")
    try:
        if crosswalk.resolve().is_relative_to(destination.resolve()):
            raise DeidError("crosswalk file must not be written inside the de-identified dataset")
    except ValueError as exc:  # pragma: no cover - different drives on Windows
        raise DeidError(f"could not validate crosswalk location: {exc}") from exc
    if source.resolve() == destination.resolve():
        raise DeidError("source and destination must be different directories")

    if destination.exists():
        shutil.rmtree(destination)
    destination.mkdir(parents=True)

    mapping: dict[tuple[str, str], str] = {}
    series: set[str] = set()
    patients: set[str] = set()
    files_processed = 0
    blanked = 0
    remapped = 0
    private_removed = 0
    masks: list[Path] = []

    for path in iter_files(source):
        relative = path.relative_to(source)
        if path.name.lower().endswith(".nii.gz"):
            masks.append(relative)
            continue
        if not is_dicom_candidate(path):
            continue
        try:
            ds = pydicom.dcmread(path)
        except Exception as exc:
            raise DeidError(f"cannot de-identify unreadable file {path}: {exc}") from exc

        # Private tags go first: they may hold anything, including whole sequences.
        private_count = sum(1 for element in ds.iterall() if element.tag.is_private)
        if private_count:
            ds.remove_private_tags()
            private_removed += private_count
        blanked += _blank_phi(ds)
        for level in _datasets(ds):
            original_patient = str(level.get("PatientID", "") or "")
            if original_patient:
                pseudonym = patient_pseudonym(original_patient, salt)
                mapping[("PatientID", original_patient)] = pseudonym
                level.PatientID = pseudonym
                if level is ds:
                    patients.add(pseudonym)
        remapped += _remap_uids(ds, salt, mapping)

        ds.PatientIdentityRemoved = "YES"
        earlier = (
            element_values(ds["DeidentificationMethod"]) if "DeidentificationMethod" in ds else []
        )
        ds.DeidentificationMethod = [DEID_METHOD, *earlier] if earlier else DEID_METHOD
        ds.preamble = b"\0" * 128
        for keyword in FILE_META_REMOVED:
            if keyword in ds.file_meta:
                delattr(ds.file_meta, keyword)
        if "SOPInstanceUID" in ds and getattr(ds, "file_meta", None):
            ds.file_meta.MediaStorageSOPInstanceUID = ds.SOPInstanceUID
        series.add(str(ds.SeriesInstanceUID))

        target = destination / _safe_path(relative, mapping)
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            ds.save_as(target, enforce_file_format=True)
        except Exception as exc:
            raise DeidError(f"could not write de-identified file {target}: {exc}") from exc
        files_processed += 1

    for relative in masks:
        target = destination / _safe_path(relative, mapping)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source / relative, target)

    if files_processed == 0:
        raise DeidError(f"no DICOM files found under {source}")
    _write_crosswalk(crosswalk, mapping)
    return DeidSummary(
        source=str(source),
        destination=str(destination),
        crosswalk=str(crosswalk),
        files_processed=files_processed,
        series_count=len(series),
        patient_count=len(patients),
        tags_blanked=blanked,
        tags_remapped=remapped,
        private_tags_removed=private_removed,
        masks_copied=len(masks),
    )
