"""Regression tests for what real scanner headers did to the pipeline.

Each case was found on public TCIA scans and is rebuilt here on synthetic slices.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pydicom
import pytest
from pydicom.dataset import Dataset
from pydicom.sequence import Sequence

from dicomvolumeqc.config import load_config
from dicomvolumeqc.deid import (
    collect_names,
    collect_patient_ids,
    deidentify_dataset,
    scan_corpus,
)
from dicomvolumeqc.fixtures import build_fixture_set
from dicomvolumeqc.ingest import AIR_HU, discover_series, load_volume
from dicomvolumeqc.models import SeriesRef, Volume
from dicomvolumeqc.pipeline import run_export
from dicomvolumeqc.preprocess import resample_isotropic
from dicomvolumeqc.qc import run_qc


@pytest.fixture(scope="module")
def clean_series(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("real_world")
    build_fixture_set(root)
    return root / "raw" / "PAT001" / "clean_axial_070"


def _edit(source: Path, target: Path, change) -> SeriesRef:
    """Copy a series, applying ``change(dataset, index)`` to every slice."""
    target.mkdir(parents=True)
    for index, path in enumerate(sorted(source.glob("*.dcm"))):
        ds = pydicom.dcmread(path)
        change(ds, index)
        ds.save_as(target / path.name)
    (ref,) = discover_series(target)
    return ref


def _codes(ref: SeriesRef) -> list[str]:
    return run_qc([ref], load_config()).series[0].fail_codes


def _pad(declared, stored: int = -2000):
    def change(ds: Dataset, index: int) -> None:
        pixels = ds.pixel_array.astype(np.int16)
        pixels[:4] = stored
        ds.PixelRepresentation = 1
        ds.PixelData = pixels.tobytes()
        ds.RescaleSlope, ds.RescaleIntercept = 1, -1024
        if declared is not None:
            ds.add_new("PixelPaddingValue", "US" if declared > 0 else "SS", declared)

    return change


@pytest.mark.parametrize("declared", [-2000, 63536])
def test_declared_padding_becomes_air(clean_series: Path, tmp_path: Path, declared: int) -> None:
    ref = _edit(clean_series, tmp_path / "s", _pad(declared))
    volume = load_volume(ref)
    assert np.all(volume.array[:, :4] == AIR_HU)
    assert volume.meta.padded_voxels == volume.array[:, :4].size
    assert "HU_OUT_OF_RANGE" not in _codes(ref)


def test_undeclared_padding_is_still_quarantined(clean_series: Path, tmp_path: Path) -> None:
    ref = _edit(clean_series, tmp_path / "s", _pad(None))
    assert "HU_OUT_OF_RANGE" in _codes(ref)


def test_padding_that_could_be_tissue_is_left_alone(clean_series: Path, tmp_path: Path) -> None:
    ref = _edit(clean_series, tmp_path / "s", _pad(1064, stored=1064))
    volume = load_volume(ref)
    assert np.all(volume.array[:, :4] == 40)
    assert volume.meta.padded_voxels == 0


def test_repeat_scans_at_the_same_positions_are_quarantined(
    clean_series: Path, tmp_path: Path
) -> None:
    def stack_two_scans(ds: Dataset, index: int) -> None:
        x, y, _ = ds.ImagePositionPatient
        ds.ImagePositionPatient = [x, y, (index // 2) * 2.5]

    assert _codes(_edit(clean_series, tmp_path / "s", stack_two_scans)) == [
        *(["MASK_GRID_MISMATCH"] if list((tmp_path / "s").glob("*.nii.gz")) else []),
        "REPEATED_POSITIONS",
    ]


def test_tilted_gantry_is_quarantined_even_below_the_axial_limit(
    clean_series: Path, tmp_path: Path
) -> None:
    tilt = np.radians(4)

    def lean(ds: Dataset, index: int) -> None:
        ds.ImageOrientationPatient = [1, 0, 0, 0, float(np.cos(tilt)), float(np.sin(tilt))]
        ds.ImagePositionPatient = [0, 0, index * 2.5]

    assert _codes(_edit(clean_series, tmp_path / "s", lean)) == ["SHEARED_STACK"]


def test_resampling_fills_beyond_the_last_slice_with_air(clean_series: Path) -> None:
    (ref,) = discover_series(clean_series)
    volume = load_volume(ref)
    air = Volume(
        np.full((10, 8, 8), AIR_HU, np.float32), (1, 1, 5), (0, 0, 0), volume.direction, volume.meta
    )
    assert np.all(resample_isotropic(air, 1.0, outside=AIR_HU).array == AIR_HU)


@pytest.fixture(scope="module")
def messy_tree(clean_series: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A series laid out and filled in like a clinical archive."""

    root = tmp_path_factory.mktemp("messy")
    first = pydicom.dcmread(sorted(clean_series.glob("*.dcm"))[0])
    folder = root / "raw" / "6670427471" / str(first.SeriesInstanceUID)
    slices = sorted(clean_series.glob("*.dcm"))
    first_uid = str(first.SOPInstanceUID)

    def fill(ds: Dataset, index: int) -> None:
        ds.PatientID, ds.PatientName = "6670427471", "Rivera^Michael"
        ds.ImageComments = "Ordered by Dr. Miller for Michael Rivera"
        ds.ReferringPhysicianAddress = "281 Nunez Street"
        ds.Occupation = "Lawyer"
        ds.PerformedProcedureStepStartTime = "103848"
        dose = Dataset()
        dose.SeriesDescription = "PRE BX for Michael Rivera"
        dose.KVP = 120
        ds.ExposureDoseSequence = Sequence([dose])
        link = Dataset()
        link.ReferencedSOPClassUID = "1.2.840.10008.5.1.4.1.1.2"
        link.ReferencedSOPInstanceUID = first_uid
        ds.ReferencedImageSequence = Sequence([link])
        ds.ConvolutionKernel = "B40f"
        ds.DeidentificationMethod = "earlier method"
        ds.file_meta.SourceApplicationEntityTitle = "RIVERA_PACS"

    _edit(clean_series, folder, fill)
    shutil.copy(next(clean_series.glob("*.nii.gz")), folder / f"{folder.name}_mask.nii.gz")
    assert len(slices) == len(list(folder.glob("*.dcm")))
    return root


def test_clinical_style_headers_are_cleaned(messy_tree: Path) -> None:
    raw, out = messy_tree / "raw", messy_tree / "deid"
    deidentify_dataset(raw, out, load_config().deid_salt, messy_tree / "crosswalk.csv")
    assert scan_corpus(out, collect_patient_ids(raw), collect_names(raw)) == []
    everything = b"".join(p.read_bytes() for p in out.rglob("*") if p.is_file()).lower()
    for secret in (b"rivera", b"miller", b"nunez", b"lawyer", b"6670427471"):
        assert secret not in everything
    assert "6670427471" not in "".join(str(p.relative_to(out)) for p in out.rglob("*"))
    assert len(list(out.rglob("*_mask.nii.gz"))) == 1

    files = [pydicom.dcmread(p) for p in sorted(out.rglob("*.dcm"))]
    ds = files[1]
    # Links between images survive, class UIDs and technical tags are untouched.
    link = ds.ReferencedImageSequence[0]
    assert link.ReferencedSOPInstanceUID == files[0].SOPInstanceUID
    assert link.ReferencedSOPClassUID == "1.2.840.10008.5.1.4.1.1.2"
    assert ds.ConvolutionKernel == "B40f"
    assert ds.ExposureDoseSequence[0].KVP == 120
    assert list(ds.DeidentificationMethod)[1:] == ["earlier method"]


def test_audit_finds_each_kind_of_leak(messy_tree: Path) -> None:
    raw = messy_tree / "raw"
    leaks = scan_corpus(raw, collect_patient_ids(raw), collect_names(raw))
    found = {(leak.reason, leak.tag) for leak in leaks}
    for tag in ("ImageComments", "ReferringPhysicianAddress", "SeriesDescription"):
        assert ("PHI_TAG", tag) in found
    assert ("RESIDUAL_ORIGINAL_ID", "PatientID") in found


def test_audit_searches_allowed_tags_for_names(messy_tree: Path, tmp_path: Path) -> None:
    raw = messy_tree / "raw"
    ds = pydicom.dcmread(next(raw.rglob("*.dcm")))
    ds.WindowCenterWidthExplanation = "window for michael"
    ds.save_as(tmp_path / "x.dcm")
    leaks = scan_corpus(tmp_path, original_names=["Rivera^Michael"])
    assert "WindowCenterWidthExplanation" in {
        leak.tag for leak in leaks if leak.reason == "RESIDUAL_ORIGINAL_NAME"
    }


def test_export_holds_one_volume_at_a_time(
    messy_tree: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import dicomvolumeqc.pipeline as pipeline

    root = tmp_path / "corpus"
    build_fixture_set(root)
    saved: list[int] = []
    made = 0
    original = pipeline.preprocess_series

    def counting(ref, config):
        nonlocal made
        saved.append(len(list((tmp_path / "out").rglob("volume.npy"))) - made)
        made += 1
        return original(ref, config)

    monkeypatch.setattr(pipeline, "preprocess_series", counting)
    result = run_export(load_config(), root / "raw", tmp_path / "reports", tmp_path / "out")
    assert result["export"]["records"] == made > 1
    assert set(saved) == {0}
