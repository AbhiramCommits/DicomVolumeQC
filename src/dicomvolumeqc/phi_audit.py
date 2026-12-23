"""Independent PHI leak auditor and deterministic pseudonym primitives."""

from __future__ import annotations

import hashlib
import hmac
import json
import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from importlib import resources
from pathlib import Path

import pydicom
from pydicom.datadict import keyword_for_tag
from pydicom.dataelem import DataElement
from pydicom.dataset import Dataset

UID_REMAP_TAGS: tuple[str, ...] = (
    "StudyInstanceUID",
    "SeriesInstanceUID",
    "SOPInstanceUID",
    "FrameOfReferenceUID",
)

_PROFILE = json.loads(
    resources.files("dicomvolumeqc").joinpath("ps315_basic_profile.json").read_text()
)
PROFILE_ACTIONS: dict[int, str] = {int(tag, 16): act for tag, act in _PROFILE["actions"].items()}
"""Tag -> action of the DICOM PS3.15 Basic Application Confidentiality Profile."""

PHI_TAGS: tuple[str, ...] = tuple(
    keyword for tag in PROFILE_ACTIONS if (keyword := keyword_for_tag(tag))
)

FILE_META_REMOVED: tuple[str, ...] = (
    "SourceApplicationEntityTitle",
    "SendingApplicationEntityTitle",
    "ReceivingApplicationEntityTitle",
    "PrivateInformationCreatorUID",
    "PrivateInformation",
)
_TEXT_VRS = {"AE", "LO", "LT", "PN", "SH", "ST", "UC", "UR", "UT"}

_PATIENT_PSEUDONYM = re.compile(r"^PSN-[0-9a-f]{16}$")
_UID_PSEUDONYM = re.compile(r"^2\.25\.\d{1,40}$")
_FULL_DATE = re.compile(r"^\d{8}$")
_SKIP_SUFFIXES = {
    ".nii",
    ".json",
    ".txt",
    ".csv",
    ".md",
    ".png",
    ".jpg",
    ".jpeg",
    ".yaml",
    ".yml",
    ".npy",
    ".npz",
}


@dataclass(frozen=True)
class Leak:
    """One surviving PHI signal found by the independent auditor."""

    path: str
    tag: str
    reason: str
    value: str = ""

    def __str__(self) -> str:
        return f"{self.reason}:{self.tag} in {self.path}"


def iter_files(root: Path) -> Iterator[Path]:
    for path in sorted(root.rglob("*")):
        if path.is_file() and not path.name.startswith("."):
            yield path


def is_dicom_candidate(path: Path) -> bool:
    return not (path.name.lower().endswith(".nii.gz") or path.suffix.lower() in _SKIP_SUFFIXES)


def _digest(salt: str, kind: str, value: str) -> str:
    return hmac.new(salt.encode(), f"{kind}:{value}".encode(), hashlib.sha256).hexdigest()


def patient_pseudonym(value: str, salt: str) -> str:
    """Stable patient pseudonym; identical input always maps to the same value."""
    return "PSN-" + _digest(salt, "patient", value)[:16]


def uid_pseudonym(value: str, salt: str, kind: str = "uid") -> str:
    """Stable DICOM UID pseudonym (2.25 dotted-decimal, under 64 characters)."""
    return "2.25." + str(int(_digest(salt, kind, value)[:32], 16))


def needs_removal(element: DataElement) -> bool:
    """True if the confidentiality profile does not allow this element as it stands.

    UIDs are remapped instead of removed, and sequences that link images are kept.
    """
    if element.tag.is_private or element.keyword == "PatientID" or element.VR == "UI":
        return False
    group, number = element.tag.group, element.tag.element
    if group & 0xFF00 == 0x5000 or (group & 0xFF00 == 0x6000 and number in (0x3000, 0x4000)):
        return True
    action = PROFILE_ACTIONS.get(int(element.tag))
    return action is not None and not (element.VR == "SQ" and "U" in action)


def is_instance_uid(element: DataElement) -> bool:
    """True for UIDs that identify an object, not a class, syntax or code list."""
    if element.VR != "UI":
        return False
    if element.keyword.endswith(("ClassUID", "TransferSyntaxUID")):
        return False
    return element.keyword in UID_REMAP_TAGS or int(element.tag) in PROFILE_ACTIONS


def element_values(element: DataElement) -> list[str]:
    """The element's non-empty values as text."""
    if element.value is None:
        return []
    values = element.value if element.VM > 1 else [element.value]
    return [text for value in values if (text := str(value).strip())]


def is_pseudonym(keyword: str, value: str) -> bool:
    if keyword == "PatientID":
        return bool(_PATIENT_PSEUDONYM.fullmatch(value))
    if keyword in UID_REMAP_TAGS:
        return bool(_UID_PSEUDONYM.fullmatch(value))
    return False


def _name_words(names: Iterable[str]) -> set[str]:
    return {w.lower() for name in names for w in re.findall(r"[A-Za-z]{4,}", name)}


def scan_for_phi(
    path: str | Path, original_ids: Iterable[str] = (), original_names: Iterable[str] = ()
) -> list[Leak]:
    """Audit one file for surviving PHI without trusting the de-identifier.

    ``original_ids`` are searched for in the raw bytes, and the words of
    ``original_names`` in every text value, so identifiers copied into an unexpected
    place are found even when the tag itself is allowed.
    """
    file_path = Path(path)
    try:
        ds = pydicom.dcmread(file_path, force=True)
        raw = file_path.read_bytes()
    except Exception:
        return [Leak(str(file_path), "", "UNREADABLE_FILE")]
    if len(ds) == 0:
        return [Leak(str(file_path), "", "UNREADABLE_FILE")]
    leaks: list[Leak] = []
    words = _name_words(original_names)

    def add(tag: str, reason: str, value: str) -> None:
        leaks.append(Leak(str(file_path), tag, reason, value))

    for element in _all_elements(ds):
        tag = element.keyword or str(element.tag)
        value = "" if element.VR == "SQ" else "\\".join(element_values(element))
        if element.tag.is_private:
            add(tag, "PRIVATE_TAG", value)
        elif element.keyword == "PatientID" or is_instance_uid(element):
            kind = "PatientID" if element.keyword == "PatientID" else "SOPInstanceUID"
            if any(not is_pseudonym(kind, v) for v in element_values(element)):
                add(tag, "PHI_TAG", value)
        elif element.VR in ("DA", "DT") and value:
            add(tag, "FULL_PRECISION_DATE", value)
        elif needs_removal(element) and (value or element.VR == "SQ"):
            add(tag, "PHI_TAG", value)
        elif element.VR in _TEXT_VRS and words & _name_words([value]):
            add(tag, "RESIDUAL_ORIGINAL_NAME", value)

    for original in original_ids:
        if original and original.encode("utf-8") in raw:
            add("PatientID", "RESIDUAL_ORIGINAL_ID", original)
    return leaks


def _all_elements(ds: Dataset) -> Iterator[DataElement]:
    """Every element at every depth, and the parts of the file header that can hold PHI."""
    yield from ds.iterall()
    meta = getattr(ds, "file_meta", None)
    for keyword in FILE_META_REMOVED:
        if meta is not None and keyword in meta:
            element = meta[keyword]
            yield DataElement(0x00080055, "AE", str(element.value))


def scan_corpus(
    root: str | Path, original_ids: Iterable[str] = (), original_names: Iterable[str] = ()
) -> list[Leak]:
    """Audit every DICOM file below ``root``."""
    base = Path(root)
    original_ids, original_names = list(original_ids), list(original_names)
    leaks: list[Leak] = []
    for path in iter_files(base):
        if is_dicom_candidate(path):
            leaks.extend(scan_for_phi(path, original_ids, original_names))
            relative = str(path.relative_to(base))
            for original in original_ids:
                if original in relative:
                    leaks.append(Leak(str(path), "PatientID", "RESIDUAL_ORIGINAL_ID", relative))
    return leaks


def collect_names(root: str | Path) -> list[str]:
    """Collect the person names in the original headers."""
    found: set[str] = set()
    for path in iter_files(Path(root)):
        if not is_dicom_candidate(path):
            continue
        try:
            ds = pydicom.dcmread(path, stop_before_pixels=True, force=True)
        except Exception:
            continue
        for element in ds.iterall():
            if element.VR == "PN":
                found.update(element_values(element))
    return sorted(found)


def collect_patient_ids(root: str | Path) -> list[str]:
    """Collect original PatientID values before de-identification."""
    base = Path(root)
    found: set[str] = set()
    for path in iter_files(base):
        if not is_dicom_candidate(path):
            continue
        try:
            ds = pydicom.dcmread(path, stop_before_pixels=True, force=True)
        except Exception:
            continue
        value = str(ds.get("PatientID", "") or "")
        if value:
            found.add(value)
    return sorted(found)
