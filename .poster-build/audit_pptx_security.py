from __future__ import annotations

import json
import posixpath
import sys
import zipfile
from pathlib import Path, PurePosixPath
from xml.etree import ElementTree as ET


P_NS = "http://schemas.openxmlformats.org/presentationml/2006/main"
A_NS = "http://schemas.openxmlformats.org/drawingml/2006/main"
R_NS = "http://schemas.openxmlformats.org/package/2006/relationships"
CP_NS = "http://schemas.openxmlformats.org/package/2006/metadata/core-properties"
DC_NS = "http://purl.org/dc/elements/1.1/"


def inspect(path: Path) -> dict[str, object]:
    if path.suffix.lower() != ".pptx":
        raise ValueError("Expected a .pptx file")

    findings: list[dict[str, str]] = []
    forbidden_tokens = (
        "vbaproject",
        "/activex/",
        "/customui/",
        "/embeddings/",
        "/oleobjects/",
        "/ctrlprops/",
        "/printersettings/",
    )

    with zipfile.ZipFile(path) as archive:
        infos = archive.infolist()
        names = [info.filename for info in infos]
        lowered = [name.lower() for name in names]

        if len(names) != len(set(names)):
            findings.append({"code": "DUPLICATE_ZIP_MEMBER", "detail": "Duplicate package paths found"})

        for info in infos:
            member = PurePosixPath(info.filename)
            if member.is_absolute() or ".." in member.parts or "\\" in info.filename:
                findings.append({"code": "UNSAFE_ZIP_PATH", "detail": info.filename})
            if info.file_size > 128 * 1024 * 1024:
                findings.append({"code": "OVERSIZED_MEMBER", "detail": info.filename})
            if info.compress_size and info.file_size / info.compress_size > 100:
                findings.append({"code": "EXCESSIVE_COMPRESSION_RATIO", "detail": info.filename})

        for name, low in zip(names, lowered):
            if any(token in low for token in forbidden_tokens):
                findings.append({"code": "FORBIDDEN_PACKAGE_PART", "detail": name})
            if low.endswith(".bin") or low.endswith(".exe") or low.endswith(".dll"):
                findings.append({"code": "EXECUTABLE_OR_BINARY_PART", "detail": name})

        external_relationships: list[str] = []
        missing_targets: list[str] = []
        for rel_name in [name for name in names if name.endswith(".rels")]:
            root = ET.fromstring(archive.read(rel_name))
            rel_dir = posixpath.dirname(posixpath.dirname(rel_name))
            for rel in root.findall(f"{{{R_NS}}}Relationship"):
                target = rel.attrib.get("Target", "")
                if rel.attrib.get("TargetMode") == "External":
                    external_relationships.append(f"{rel_name}: {target}")
                    continue
                if not target or target.startswith("#"):
                    continue
                resolved = posixpath.normpath(posixpath.join(rel_dir, target))
                if resolved.startswith("../") or resolved not in names:
                    missing_targets.append(f"{rel_name}: {target} -> {resolved}")

        if external_relationships:
            findings.append({"code": "EXTERNAL_RELATIONSHIP", "detail": "; ".join(external_relationships)})
        if missing_targets:
            findings.append({"code": "MISSING_RELATIONSHIP_TARGET", "detail": "; ".join(missing_targets)})

        content_types = archive.read("[Content_Types].xml").lower()
        for token in (b"macroenabled", b"vba", b"activex", b"oleobject"):
            if token in content_types:
                findings.append({"code": "FORBIDDEN_CONTENT_TYPE", "detail": token.decode("ascii")})

        slide_names = sorted(
            name
            for name in names
            if name.startswith("ppt/slides/slide") and name.endswith(".xml") and "/_rels/" not in name
        )
        text_runs = 0
        text_runs_with_english = 0
        picture_count = 0
        pictures_with_alt = 0
        picture_alt_texts: list[str] = []
        for slide_name in slide_names:
            root = ET.fromstring(archive.read(slide_name))
            texts = root.findall(f".//{{{A_NS}}}t")
            text_runs += len(texts)
            for text in texts:
                parent = None
                for candidate in root.iter():
                    if text in list(candidate):
                        parent = candidate
                        break
                lang = ""
                if parent is not None:
                    rpr = parent.find(f"{{{A_NS}}}rPr")
                    if rpr is not None:
                        lang = rpr.attrib.get("lang", "")
                if lang.lower().startswith("en"):
                    text_runs_with_english += 1

            for pic in root.findall(f".//{{{P_NS}}}pic"):
                picture_count += 1
                c_nv_pr = pic.find(f".//{{{P_NS}}}cNvPr")
                if c_nv_pr is not None:
                    alt = c_nv_pr.attrib.get("descr", "").strip()
                    if alt:
                        pictures_with_alt += 1
                        picture_alt_texts.append(alt)

        core = {}
        if "docProps/core.xml" in names:
            core_root = ET.fromstring(archive.read("docProps/core.xml"))
            core = {
                "title": (core_root.findtext(f"{{{DC_NS}}}title") or "").strip(),
                "subject": (core_root.findtext(f"{{{DC_NS}}}subject") or "").strip(),
                "creator": (core_root.findtext(f"{{{DC_NS}}}creator") or "").strip(),
            }

    return {
        "safe": not findings,
        "path": str(path.resolve()),
        "member_count": len(names),
        "slide_count": len(slide_names),
        "findings": findings,
        "external_relationship_count": len(external_relationships),
        "macro_or_active_content_count": sum(
            finding["code"] in {"FORBIDDEN_PACKAGE_PART", "EXECUTABLE_OR_BINARY_PART", "FORBIDDEN_CONTENT_TYPE"}
            for finding in findings
        ),
        "accessibility_metadata": {
            "text_run_count": text_runs,
            "text_runs_explicitly_english": text_runs_with_english,
            "picture_count": picture_count,
            "pictures_with_alt_text": pictures_with_alt,
            "picture_alt_texts": picture_alt_texts,
            "manual_powerpoint_accessibility_check_still_required": True,
        },
        "core_properties": core,
        "claim_boundary": "Static ZIP/XML inspection only; manual PowerPoint accessibility review is still required.",
    }


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit("usage: audit_pptx_security.py INPUT.pptx OUTPUT.json")
    report = inspect(Path(sys.argv[1]))
    Path(sys.argv[2]).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if not report["safe"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
