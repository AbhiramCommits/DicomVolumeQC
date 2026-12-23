#!/usr/bin/env python
"""Combine the TCIA run into one small file, ``reports/tcia/results.json``.

Reads the QC, de-identification and planted-value reports and the output of
``dvqc export --json`` (first argument). Series are listed by their public TCIA UID.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

from dicomvolumeqc.config import load_config
from dicomvolumeqc.deid import uid_pseudonym

REPORTS = Path("reports/tcia")


def main() -> None:
    text = Path(sys.argv[1]).read_text()
    export = json.loads(text[text.index("{\n") :])
    listing = json.loads(Path("configs/tcia_cptac.json").read_text())
    qc = json.loads((REPORTS / "cptac/qc_report.json").read_text())
    by_uid = {entry["series_uid"]: entry for entry in qc["series"]}
    salt = load_config().deid_salt
    rows = []
    for item in listing["series"]:
        entry = by_uid[uid_pseudonym(item["SeriesInstanceUID"], salt)]
        rows.append(
            {
                "series": item["SeriesInstanceUID"],
                "maker": item["Manufacturer"],
                "description": item["SeriesDescription"],
                "slices": item["ImageCount"],
                "exported": entry["verdict"] != "QUARANTINE",
                "failed_rules": [
                    f["code"] for f in entry["findings"] if f["severity"] == "FAIL"
                ],
                "padded_voxels": entry.get("padded_voxels", 0),
            }
        )
    rules = Counter(code for row in rows for code in set(row["failed_rules"]))
    stages = {k: round(v, 2) for k, v in export["stage_seconds"].items()}
    result = {
        "collection": listing["collection"],
        "licence": listing["licence"],
        "series": len(rows),
        "patients": len({item["PatientID"] for item in listing["series"]}),
        "slices": sum(row["slices"] for row in rows),
        "exported": sum(row["exported"] for row in rows),
        "quarantined": sum(not row["exported"] for row in rows),
        "series_per_failed_rule": dict(rules.most_common()),
        "manifest": {k: export["verification"][k] for k in ("ok", "files_checked", "digest_ok")},
        "split": export["split"]["counts"],
        "stage_seconds": stages,
        "seconds_per_series": round(sum(stages.values()) / len(rows), 2),
        "deidentification": {
            name: json.loads((REPORTS / name / "deid_report.json").read_text())
            for name in ("cptac", "phi")
        },
        "planted_values": json.loads((REPORTS / "phi/planted_score.json").read_text()),
        "per_series": rows,
    }
    (REPORTS / "results.json").write_text(json.dumps(result, indent=1) + "\n")
    shown = ("series", "exported", "quarantined", "series_per_failed_rule", "seconds_per_series")
    print({k: result[k] for k in shown})


if __name__ == "__main__":
    main()
