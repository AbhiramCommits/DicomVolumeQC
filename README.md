# DicomVolumeQC

DicomVolumeQC turns DICOM CT series into a de-identified, quality-checked 3D dataset for
machine learning. It rebuilds volumes from slice geometry, quarantines series that break
spatial or intensity rules, removes patient details and audits the result, resamples to
1 mm, splits by patient, and exports everything with a SHA-256 manifest.

Runs on a laptop CPU; the results below are from a Mac.

## Results on real scans

36 CT series (1,635 slices, 6 patients, GE, Philips and Siemens) from
[CPTAC-LUAD](https://doi.org/10.7937/K9/TCIA.2018.PAT12TBS) on The Cancer Imaging Archive.
Whole studies were picked at random per scanner maker, so scouts, reformats and biopsy
scans came along as they are in the archive.

| | Before the fixes | Now |
| --- | ---: | ---: |
| Series exported | 15 | 17 |
| Series quarantined | 21 | 19 |
| Leaks the audit finds after cleaning | 24 (run refused) | 0 |
| Planted identifying values left (see below) | 19 of 485 | 3 of 485 |

Why the 19 series are quarantined (a series can break several rules):

| Rule | Series | What they are |
| --- | ---: | --- |
| `NON_AXIAL` | 12 | scouts, and sagittal or coronal reformats |
| `NONUNIFORM_SPACING` | 9 | repeat biopsy scans, reformats, stacks with missing slices |
| `SLICE_GAP` | 7 | missing slices |
| `TOO_FEW_SLICES` | 6 | scouts |
| `REPEATED_POSITIONS` | 6 | the same slab scanned several times |
| `INCONSISTENT_GEOMETRY` | 5 | two views or orientations in one series |
| `SHEARED_STACK` | 5 | the same five series |
| `DUPLICATE_SLICES` | 1 | a scout stored 13 times |

All 17 exported volumes pass manifest verification. Quality checks, resampling, export
and verification take 1.2 s per series.

### What real data broke

- **False quarantines.** GE scans fill the corners outside the scan circle with -3024 HU,
  which failed the density check. Declared padding is now read as air. One scanner writes
  that padding value with the wrong sign, which is handled too. No threshold changed.
- **A false pass.** A biopsy series of two repeat scans was stacked into one volume and
  exported. Slices that share a position are now quarantined, and so are tilted stacks.
- **Water beyond the last slice.** Resampling filled the space past the last slice with
  0 HU, which is water. It is now air.
- **Memory.** All volumes were held in memory until export. Now it is one at a time.

### De-identification

[Pseudo-PHI-DICOM-Data](https://doi.org/10.7937/s17z-r072) has real scans with made-up
patient details planted in the headers, plus copies cleaned by TCIA's curators. Every
value the curators changed in the five CT scans counts as something to remove:

| Planted values | Total | Left before | Left now |
| --- | ---: | ---: | ---: |
| UIDs | 292 | 9 | 0 |
| Dates | 146 | 0 | 0 |
| Names, addresses, phone numbers, notes | 47 | 10 | 3 |

The three left are procedure names such as "CT ABD AND/OR PEL - CD". Before the fixes the
audit reported zero leaks here, because it used the same short tag list as the cleaner.
The changes:

- The tag list is now the DICOM standard's own (PS3.15 Basic Profile, 653 tags instead
  of 41), applied inside nested sequences as well.
- The audit also searches every text field for words from the original names.
- References between images are remapped with the images, so links still work.
- Folder and file names that contain a patient ID or UID are replaced too.

24 tags needed to read and measure the volumes (geometry, scaling, kernel, scanner) are
checked to be identical before and after. Study and series descriptions, age, sex and
contrast agent are removed, as the Basic Profile asks, even where TCIA had kept them.

Per-series results are in [`reports/tcia/results.json`](reports/tcia/results.json), and
the run before the fixes in
[`reports/tcia/before_fixes.json`](reports/tcia/before_fixes.json).

## Synthetic regression set

17 generated series with known defects run in CI on every push. Eight have a defect and
all eight are quarantined; the other nine are exported. Mask overlap (Dice) after a
round trip through a coarser grid is 0.940 to 0.980. The numbers are in
[`reports/metrics.json`](reports/metrics.json).

## How it works

```text
DICOM series ─► de-identify and audit ─► rebuild volume ─► QC rules ─► quarantine report
                                                              │ pass or warn
                                                              ▼
      verify ◄─ SHA-256 manifest ◄─ export ◄─ split by patient ◄─ window, 1 mm resample
```

The rules and their thresholds are explained in [`docs/QC_RULES.md`](docs/QC_RULES.md)
and set in `configs/default.yaml`. Pseudonyms are salted hashes, so a patient keeps the
same pseudonym across runs. The table that links them back is written outside the dataset.

## What is validated

| Validated | Not validated |
| --- | --- |
| Reading, QC and export on 36 real series from three scanner makers | Enhanced or multi-frame DICOM, other modalities |
| Header cleaning against TCIA's curated copies (5 CT scans) | Text burned into the pixels, faces in head scans |
| Tilted-gantry rule on synthetic slices | Tilted-gantry rule on real scans; the sample has none |
| Mask alignment on synthetic masks | Real segmentation masks |

## How to run

Needs Python 3.11 or 3.12.

```bash
python3.11 -m venv .venv && source .venv/bin/activate
make install
make pipeline   # synthetic set, offline, a few seconds
make tcia       # real scans: 1.2 GB download, about 5 GB of disk
make test
```

For your own scans, change the `deid` salt in the config first:

```bash
dvqc deid   --input /path/to/dicom --out data/deid --crosswalk private/crosswalk.csv
dvqc export --input data/deid --out export
dvqc verify --export export
```

A mask goes beside its series as `<name>_mask.nii.gz`. A missing mask is only a warning.

## Limitations

- Six patients are too few for a balanced split: one patient has 12 of the 17 exported
  series, so train has one patient and validation three.
- The quarantine reasons were checked against the headers, not by a radiologist.
- Dates are removed, not shifted, so time between scans is lost.
- This is not a certified medical device, and passing the audit does not replace an
  institution's own review.

## What I learned

- **An audit can't share its blind spots with the code it checks.** Mine used the same short tag list as the cleaner, so it
  reported zero leaks while 19 of 485 planted values were still there. Three are left now that both follow the DICOM standard.
- **Real scans break rules that synthetic ones pass.** GE scanners fill the corners with -3024 HU, which failed my density check
  even though the scans were fine.
- **A false pass is worse than a false alarm.** Two repeat biopsy scans were stacked into one volume and exported. Slices that
  share a position are now quarantined.
- **Zero is a real value in CT.** Filling empty space with 0 HU filled it with water. It has to be air.
- **I can fix a rule without loosening it.** The extra scans pass because padding is now read correctly. I did not change any
  threshold.

## Licence and data

Code: MIT. The scans are CC BY 4.0 (National Cancer Institute CPTAC, CPTAC-LUAD; Rutherford
et al., Pseudo-PHI-DICOM-Data). They are downloaded from TCIA and not stored here.
