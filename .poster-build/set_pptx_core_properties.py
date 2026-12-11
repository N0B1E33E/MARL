from __future__ import annotations

import os
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET


CP = "http://schemas.openxmlformats.org/package/2006/metadata/core-properties"
DC = "http://purl.org/dc/elements/1.1/"
ET.register_namespace("cp", CP)
ET.register_namespace("dc", DC)
ET.register_namespace("dcterms", "http://purl.org/dc/terms/")
ET.register_namespace("dcmitype", "http://purl.org/dc/dcmitype/")
ET.register_namespace("xsi", "http://www.w3.org/2001/XMLSchema-instance")


def set_text(root: ET.Element, tag: str, value: str) -> None:
    element = root.find(tag)
    if element is None:
        element = ET.SubElement(root, tag)
    element.text = value


def update(path: Path) -> None:
    fd, temp_name = tempfile.mkstemp(prefix="poster-core-", suffix=".pptx", dir=path.parent)
    os.close(fd)
    temp_path = Path(temp_name)
    try:
        # The source archive must be closed before the destination file is
        # replaced on Windows.
        with zipfile.ZipFile(path, "r") as source:
            core = ET.fromstring(source.read("docProps/core.xml"))
            set_text(
                core,
                f"{{{DC}}}title",
                "IGM Value Factorization vs. Policy Optimization in SMACv2: Reproducing Q+FIX-sum and Recurrent MAPPO",
            )
            set_text(core, f"{{{DC}}}subject", "CS 5180 final project research poster")
            set_text(core, f"{{{DC}}}creator", "Eric Chen")
            set_text(core, f"{{{CP}}}lastModifiedBy", "Eric Chen")
            set_text(core, f"{{{CP}}}keywords", "MARL; SMACv2; Q+FIX-sum; MAPPO; CTDE; IGM")
            core_xml = ET.tostring(core, encoding="utf-8", xml_declaration=True)
            with zipfile.ZipFile(temp_path, "w") as target:
                for info in source.infolist():
                    data = core_xml if info.filename == "docProps/core.xml" else source.read(info.filename)
                    target.writestr(info, data)
        shutil.copyfile(temp_path, path)
    finally:
        if temp_path.exists():
            temp_path.unlink()


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("usage: set_pptx_core_properties.py POSTER.pptx")
    update(Path(sys.argv[1]))


if __name__ == "__main__":
    main()
