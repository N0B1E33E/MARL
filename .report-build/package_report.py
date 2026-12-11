"""Package only the self-contained LaTeX sources and checked report evidence."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import shutil
import zipfile

import pymupdf

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "output/report"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    expected_pages = {"main.pdf": 6, "report_with_appendix.pdf": 8}
    for name, count in expected_pages.items():
        with pymupdf.open(REPORT / name) as pdf:
            assert len(pdf) == count, (name, len(pdf))
            assert all(len(page.get_text().strip()) > 100 for page in pdf)
            assert "[?]" not in "".join(page.get_text() for page in pdf)

    text = "\n".join((REPORT / name).read_text(encoding="utf-8")
                     for name in ("main.tex", "appendix.tex"))
    bib = (REPORT / "references.bib").read_text(encoding="utf-8")
    citations = {key.strip() for group in re.findall(r"\\cite\w*\{([^}]+)\}", text)
                 for key in group.split(",")}
    bibkeys = set(re.findall(r"@\w+\{([^,]+),", bib))
    assert citations <= bibkeys, citations - bibkeys
    assert len(bibkeys) == 9
    for figure in re.findall(r"\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}", text):
        assert (REPORT / figure).is_file(), figure
    for name in ("main.log", "report_with_appendix.log"):
        log = (REPORT / name).read_text(encoding="utf-8", errors="replace")
        assert not re.search(r"Citation .* undefined|Reference .* undefined|Missing character", log)
        assert "Overfull \\hbox" not in log

    sources = [REPORT / name for name in (
        "main.tex", "appendix.tex", "report_with_appendix.tex",
        "references.bib", "README.txt", "reference_verification.json",
    )]
    sources += sorted((REPORT / "figures").glob("*.pdf"))
    sources += sorted((REPORT / "figures").glob("*.json"))
    sources += sorted((REPORT / "data").glob("*.json"))
    sources += sorted((REPORT / "data").glob("*.csv"))
    manifest = {
        "main_document": "main.tex",
        "optional_extended_document": "report_with_appendix.tex",
        "overleaf_compiler": "XeLaTeX",
        "local_compiler": "Tectonic 0.17.0",
        "verified_pdf_pages": expected_pages,
        "citations_resolved": len(citations),
        "visual_review": "All six main pages and both appendix pages rendered and inspected",
        "layout_note": "ACM final-column balancing emits a sub-2pt vertical-box warning; inspection shows no clipping or footer overlap",
        "files": {str(path.relative_to(REPORT)).replace("\\", "/"): sha(path)
                  for path in sources},
    }
    manifest_path = REPORT / "source_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    sources.append(manifest_path)
    archive = REPORT / "CS5180_report_Overleaf.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as output:
        for path in sources:
            output.write(path, path.relative_to(REPORT))
    with zipfile.ZipFile(archive) as package:
        assert package.testzip() is None
        assert "main.tex" in package.namelist()
        assert not any(name.startswith(("/", "..")) for name in package.namelist())
        for relative, expected in manifest["files"].items():
            assert hashlib.sha256(package.read(relative)).hexdigest() == expected
    shutil.copyfile(REPORT / "main.pdf", REPORT / "CS5180_Report.pdf")
    shutil.copyfile(REPORT / "report_with_appendix.pdf", REPORT / "CS5180_Report_with_Appendix.pdf")
    print(f"Validated {len(sources)} source-package files and {len(citations)} references.")
    print(f"Main report: 6 pages; extended report: 8 pages.")
    print(f"Overleaf archive: {archive} ({archive.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
