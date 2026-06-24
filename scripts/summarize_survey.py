#!/usr/bin/env python3

# SPDX-FileCopyrightText: 2026 Leon Pohl <leon.pohl@unibw.de>
# SPDX-FileCopyrightText: 2026 Martin Frauendorfer
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import csv
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path


SCRIPT_PREFERRED = {
    1: "Trajectory 1",
    2: "Trajectory 2",
    3: "Trajectory 2",
    4: "Trajectory 1",
    5: "Trajectory 2",
    6: "Trajectory 2",
    7: "Trajectory 2",
}


def load_first_sheet_rows(xlsx_path: Path) -> list[list[str]]:
    with zipfile.ZipFile(xlsx_path) as archive:
        ns = {
            "a": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
            "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
        }

        shared_strings: list[str] = []
        if "xl/sharedStrings.xml" in archive.namelist():
            root = ET.fromstring(archive.read("xl/sharedStrings.xml"))
            for si in root.findall("a:si", ns):
                shared_strings.append("".join(t.text or "" for t in si.findall(".//a:t", ns)))

        workbook = ET.fromstring(archive.read("xl/workbook.xml"))
        first_sheet = workbook.find("a:sheets/a:sheet", ns)
        rel_id = first_sheet.attrib["{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"]

        rels = ET.fromstring(archive.read("xl/_rels/workbook.xml.rels"))
        relmap = {rel.attrib["Id"]: rel.attrib["Target"] for rel in rels}
        sheet_path = "xl/" + relmap[rel_id]
        sheet = ET.fromstring(archive.read(sheet_path))

        rows: list[list[str]] = []
        for row in sheet.findall(".//a:row", ns):
            values: list[str] = []
            for cell in row.findall("a:c", ns):
                cell_type = cell.attrib.get("t")
                value_node = cell.find("a:v", ns)
                inline_node = cell.find("a:is", ns)
                value = ""
                if value_node is not None:
                    value = value_node.text or ""
                    if cell_type == "s":
                        value = shared_strings[int(value)]
                elif inline_node is not None:
                    value = "".join(t.text or "" for t in inline_node.findall(".//a:t", ns))
                values.append(value)
            rows.append(values)
        return rows


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    xlsx_path = repo_root / "data" / "raw" / "survey" / "Trajectory Evaluation Survey (Responses).xlsx"
    output_dir = repo_root / "results" / "generated" / "survey"
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = load_first_sheet_rows(xlsx_path)
    header, responses = rows[0], rows[1:]

    summary_rows: list[list[str]] = [["scenario", "votes_for_script_choice", "total_non_empty_votes", "agreement_percent"]]
    total_matches = 0
    total_votes = 0

    for scenario in range(1, 8):
        column_idx = 2 + scenario
        preferred = SCRIPT_PREFERRED[scenario]
        votes = [row[column_idx] for row in responses if len(row) > column_idx and row[column_idx]]
        matches = sum(1 for vote in votes if vote == preferred)
        total_matches += matches
        total_votes += len(votes)
        agreement = 100.0 * matches / len(votes)
        summary_rows.append([str(scenario), str(matches), str(len(votes)), f"{agreement:.0f}"])

    summary_rows.append(["All", str(total_matches), str(total_votes), f"{100.0 * total_matches / total_votes:.0f}"])

    csv_path = output_dir / "survey_agreement_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerows(summary_rows)

    txt_path = output_dir / "survey_agreement_summary.txt"
    with txt_path.open("w", encoding="utf-8") as handle:
        handle.write("Header columns used from workbook:\n")
        for idx, name in enumerate(header, start=1):
            handle.write(f"{idx}. {name}\n")
        handle.write("\nAgreement summary:\n")
        for row in summary_rows[1:]:
            handle.write(", ".join(row) + "\n")

    print(f"Wrote survey summary to {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
