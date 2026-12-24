#!/usr/bin/env python
"""Extract the DICOM PS3.15 confidentiality table (E.1-1) to a small JSON file.

Usage: build_ps315_table.py chapter_E.html
The page is dicom.nema.org/medical/dicom/current/output/chtml/part15/chapter_E.html
"""

from __future__ import annotations

import html
import json
import re
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "src" / "dicomvolumeqc" / "ps315_basic_profile.json"


def main() -> None:
    page = Path(sys.argv[1]).read_text(encoding="utf-8")
    edition = re.search(r"DICOM PS3\.15 (\d{4}[a-z])", page)
    start = page.index('id="table_E.1-1"')
    table = page[start : page.index("</table>", start)]
    actions: dict[str, str] = {}
    for row in re.findall(r"<tr[^>]*>(.*?)</tr>", table, re.S):
        cells = [
            html.unescape(re.sub(r"<[^>]+>", "", cell)).replace("\u200b", "").strip()
            for cell in re.findall(r"<td[^>]*>(.*?)</td>", row, re.S)
        ]
        if len(cells) < 5:
            continue
        # Rows for whole groups (private, curve and overlay tags) are handled in code.
        match = re.fullmatch(r"\(([0-9A-F]{4}),([0-9A-F]{4})\)", cells[1])
        if match:
            actions[match[1] + match[2]] = cells[4]
    payload = {
        "source": f"DICOM PS3.15 {edition[1] if edition else ''}, table E.1-1, Basic Profile",
        "actions": dict(sorted(actions.items())),
    }
    OUT.write_text(json.dumps(payload, indent=1) + "\n")
    print(payload["source"], len(actions), "attributes")


if __name__ == "__main__":
    main()
