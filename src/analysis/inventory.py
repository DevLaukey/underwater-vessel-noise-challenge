"""Machine-readable inventory of the supplied project inputs -> reports/file_inventory.csv.

Run: python -m src.analysis.inventory
"""
import hashlib

import pandas as pd

from src import config as C

ROLES = {
    "Test (1).csv": ("test inputs", "1,500 synthetic 15-min windows; ID + 375 dB cells m01..m15 x 25 bands", "inference only"),
    "sample_submission.csv": ("submission template", "ID, share_added_vessel (0.0), score_added_vessel (0.5); same ID order as Test", "authoritative format"),
    "maritime_starter_notebook.ipynb": ("organiser starter notebook", "format notes, constant baseline, VTUAD provenance, reference audio->band conversion", "documentation"),
    "South_African_Real_Acoustics/README.md": ("SA archive readme", "scope, dB convention, caveats", "documentation"),
    "South_African_Real_Acoustics/DATA_DICTIONARY.md": ("SA data dictionary", "field meanings, QC flags", "documentation"),
    "South_African_Real_Acoustics/stations.csv": ("SA station metadata", "working coordinates (unverified), minute counts, clock status", "maps, grouping"),
    "South_African_Real_Acoustics/recorders.csv": ("SA recorder coverage", "recorder x site x period rows", "grouping"),
    "South_African_Real_Acoustics/SHA256SUMS.txt": ("checksums", "SHA-256 of SA archive files", "integrity"),
}


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    rows = []
    for p in sorted([C.TEST_CSV, C.SAMPLE_SUBMISSION_CSV, C.ROOT / "maritime_starter_notebook.ipynb"]
                    + list(C.SA_DIR.glob("*.*")) + list(C.SA_ACOUSTICS_DIR.glob("*.parquet"))):
        rel = p.relative_to(C.ROOT).as_posix()
        role, schema, use = ROLES.get(rel, ("SA station acoustics", "site, recorder, provenance, t, dur, 63 TOL_* bands (25 common), 3 QC flags; 74 columns", "backgrounds, real-data analysis"))
        rows.append({"path": rel, "bytes": p.stat().st_size, "sha256": sha256(p), "role": role,
                     "schema": schema, "use_in_project": use})
    ext = C.VTUAD_RAW
    for p in sorted(ext.glob("*")):
        rows.append({"path": p.relative_to(C.ROOT).as_posix(), "bytes": p.stat().st_size, "sha256": sha256(p),
                     "role": "external: VTUAD v1.3.2 (Zenodo 23037895, CC BY 4.0)",
                     "schema": "see dataset_card.md", "use_in_project": "passage references for controlled additions"})
    # Verify SA checksums against the supplied ledger.
    ledger = dict(line.split()[::-1] for line in (C.SA_DIR / "SHA256SUMS.txt").read_text().splitlines())
    for r in rows:
        key = r["path"].replace("South_African_Real_Acoustics/", "")
        if key in ledger:
            r["checksum_verified"] = ledger[key] == r["sha256"]
    df = pd.DataFrame(rows)
    df.to_csv(C.REPORTS / "file_inventory.csv", index=False)
    print(df[["path", "bytes", "role", "checksum_verified"]].to_string())


if __name__ == "__main__":
    main()
