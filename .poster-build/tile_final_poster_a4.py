from __future__ import annotations

import json
import math
from pathlib import Path

import pymupdf
from PIL import Image, ImageDraw, ImageFont


BUILD_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BUILD_DIR.parent
OUTPUT_DIR = PROJECT_ROOT / "output" / "pdf"
TMP_DIR = PROJECT_ROOT / "tmp" / "pdfs" / "poster_a4_tiles"

SOURCE_PDF = OUTPUT_DIR / "Eric_Chen_CS5180_MARL_Poster_A0_full_size.pdf"
EXACT_PDF = OUTPUT_DIR / "Eric_Chen_CS5180_MARL_Poster_A4_4x4_exact_100pct.pdf"
OVERLAP_PDF = OUTPUT_DIR / "Eric_Chen_CS5180_MARL_Poster_A4_4x4_overlap10mm_96pct.pdf"
GUIDE_PDF = OUTPUT_DIR / "Eric_Chen_CS5180_MARL_Poster_A4_assembly_guide.pdf"
AUDIT_JSON = OUTPUT_DIR / "Eric_Chen_CS5180_MARL_Poster_A4_audit.json"
MONTAGE_PNG = TMP_DIR / "A4_tiles_exact_montage.png"
OVERLAP_MONTAGE_PNG = TMP_DIR / "A4_tiles_overlap_montage.png"
GUIDE_PREVIEW_PNG = TMP_DIR / "A4_assembly_guide_preview.png"

MM_TO_PT = 72.0 / 25.4
A0_W_MM = 1188.0
A0_H_MM = 840.0
A4_W_MM = 297.0
A4_H_MM = 210.0
A4_W_PT = A4_W_MM * MM_TO_PT
A4_H_PT = A4_H_MM * MM_TO_PT
GRID = 4
OVERLAP_MM = 10.0


def close(actual: float, expected: float, tolerance: float = 0.25) -> bool:
    return abs(actual - expected) <= tolerance


def validate_source() -> tuple[pymupdf.Document, pymupdf.Rect]:
    if not SOURCE_PDF.exists():
        raise FileNotFoundError(SOURCE_PDF)
    source = pymupdf.open(SOURCE_PDF)
    if source.page_count != 1:
        raise ValueError(f"Expected one source page, found {source.page_count}")
    rect = source[0].rect
    if not close(rect.width, A0_W_MM * MM_TO_PT) or not close(rect.height, A0_H_MM * MM_TO_PT):
        raise ValueError(
            f"Source is not A0 landscape: {rect.width:.3f} x {rect.height:.3f} pt"
        )
    return source, rect


def save_document(document: pymupdf.Document, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        destination.unlink()
    document.save(destination, garbage=4, deflate=True)
    document.close()


def create_exact_tiles(source: pymupdf.Document, source_rect: pymupdf.Rect) -> None:
    output = pymupdf.open()
    clip_w = source_rect.width / GRID
    clip_h = source_rect.height / GRID
    for row in range(GRID):
        for col in range(GRID):
            page = output.new_page(width=A4_W_PT, height=A4_H_PT)
            clip = pymupdf.Rect(
                col * clip_w,
                row * clip_h,
                (col + 1) * clip_w,
                (row + 1) * clip_h,
            )
            page.show_pdf_page(page.rect, source, 0, clip=clip, keep_proportion=True)
    save_document(output, EXACT_PDF)


def create_overlap_tiles(source: pymupdf.Document, source_rect: pymupdf.Rect) -> dict[str, float]:
    step_x_mm = A4_W_MM - OVERLAP_MM
    step_y_mm = A4_H_MM - OVERLAP_MM
    virtual_w_mm = A4_W_MM + (GRID - 1) * step_x_mm
    virtual_h_mm = A4_H_MM + (GRID - 1) * step_y_mm
    scale = virtual_h_mm / A0_H_MM
    poster_w_mm = A0_W_MM * scale
    poster_h_mm = A0_H_MM * scale
    side_margin_mm = (virtual_w_mm - poster_w_mm) / 2.0
    if side_margin_mm < 0:
        raise ValueError("Overlap canvas is too narrow for proportional poster placement")

    virtual = pymupdf.open()
    virtual_page = virtual.new_page(
        width=virtual_w_mm * MM_TO_PT,
        height=virtual_h_mm * MM_TO_PT,
    )
    target = pymupdf.Rect(
        side_margin_mm * MM_TO_PT,
        0,
        (side_margin_mm + poster_w_mm) * MM_TO_PT,
        poster_h_mm * MM_TO_PT,
    )
    virtual_page.show_pdf_page(target, source, 0, keep_proportion=True)

    output = pymupdf.open()
    for row in range(GRID):
        for col in range(GRID):
            page = output.new_page(width=A4_W_PT, height=A4_H_PT)
            left = col * step_x_mm * MM_TO_PT
            top = row * step_y_mm * MM_TO_PT
            clip = pymupdf.Rect(left, top, left + A4_W_PT, top + A4_H_PT)
            page.show_pdf_page(page.rect, virtual, 0, clip=clip, keep_proportion=True)
    save_document(output, OVERLAP_PDF)
    virtual.close()

    return {
        "scale_percent": scale * 100.0,
        "assembled_width_mm": poster_w_mm,
        "assembled_height_mm": poster_h_mm,
        "virtual_width_mm": virtual_w_mm,
        "virtual_height_mm": virtual_h_mm,
        "side_margin_mm": side_margin_mm,
        "overlap_mm": OVERLAP_MM,
    }


def create_guide(overlap_info: dict[str, float]) -> None:
    doc = pymupdf.open()
    page = doc.new_page(width=A4_W_PT, height=A4_H_PT)
    navy = (32 / 255, 58 / 255, 100 / 255)
    blue = (0 / 255, 114 / 255, 178 / 255)
    orange = (213 / 255, 94 / 255, 0 / 255)
    gray = (70 / 255, 76 / 255, 82 / 255)

    page.insert_text((34, 42), "A4 poster assembly guide", fontsize=22, fontname="hebo", color=navy)
    page.insert_text(
        (34, 65),
        "Page order is left to right, then top to bottom. Poster pages contain no added labels.",
        fontsize=10.5,
        fontname="helv",
        color=gray,
    )

    grid_x, grid_y = 38.0, 92.0
    cell_w, cell_h = 78.0, 55.0
    for row in range(GRID):
        for col in range(GRID):
            rect = pymupdf.Rect(
                grid_x + col * cell_w,
                grid_y + row * cell_h,
                grid_x + (col + 1) * cell_w,
                grid_y + (row + 1) * cell_h,
            )
            fill = (0.93, 0.97, 0.99) if (row + col) % 2 == 0 else (0.99, 0.95, 0.92)
            page.draw_rect(rect, color=navy, fill=fill, width=0.8)
            page.insert_textbox(
                rect + (2, 7, -2, -2),
                f"R{row + 1}C{col + 1}\npage {row * GRID + col + 1}",
                fontsize=10.5,
                fontname="hebo",
                color=navy,
                align=1,
            )

    text_x = 382.0
    page.insert_text((text_x, 105), "Choose one print file", fontsize=16, fontname="hebo", color=blue)
    exact_text = (
        "Exact 100% version\n"
        "- 16 A4 landscape pages\n"
        "- Final size: 1188 x 840 mm\n"
        "- Print at Actual Size / 100%\n"
        "- Requires borderless output or a print shop"
    )
    page.insert_textbox(
        pymupdf.Rect(text_x, 122, A4_W_PT - 35, 240),
        exact_text,
        fontsize=11.5,
        fontname="helv",
        color=gray,
        lineheight=1.35,
    )

    overlap_text = (
        "10 mm overlap version - recommended for ordinary printers\n"
        f"- 16 A4 landscape pages, {overlap_info['scale_percent']:.1f}% scale\n"
        f"- Poster content: {overlap_info['assembled_width_mm']:.1f} x "
        f"{overlap_info['assembled_height_mm']:.1f} mm\n"
        "- Print at Actual Size / 100%\n"
        "- Overlay adjacent sheets by 10 mm and align repeated content"
    )
    page.insert_textbox(
        pymupdf.Rect(text_x, 255, A4_W_PT - 35, 385),
        overlap_text,
        fontsize=11.5,
        fontname="helv",
        color=gray,
        lineheight=1.35,
    )

    page.insert_text((text_x, 410), "Print checks", fontsize=16, fontname="hebo", color=orange)
    checks = (
        "1. Select A4 landscape.\n"
        "2. Disable Fit, Shrink, and Scale to printable area.\n"
        "3. Print one test page first.\n"
        "4. Confirm the PDF viewer reports 297 x 210 mm.\n"
        "5. Assemble rows 1 to 4 from top to bottom."
    )
    page.insert_textbox(
        pymupdf.Rect(text_x, 427, A4_W_PT - 35, 545),
        checks,
        fontsize=11.5,
        fontname="helv",
        color=gray,
        lineheight=1.35,
    )

    line_y = A4_H_PT - 38
    line_x1 = 38.0
    line_x2 = line_x1 + 100.0 * MM_TO_PT
    page.draw_line((line_x1, line_y), (line_x2, line_y), color=orange, width=1.8)
    page.draw_line((line_x1, line_y - 6), (line_x1, line_y + 6), color=orange, width=1.8)
    page.draw_line((line_x2, line_y - 6), (line_x2, line_y + 6), color=orange, width=1.8)
    page.insert_text(
        (line_x1, line_y - 10),
        "100 mm calibration line",
        fontsize=10.5,
        fontname="helv",
        color=orange,
    )

    save_document(doc, GUIDE_PDF)


def validate_output(path: Path, expected_pages: int) -> dict[str, object]:
    document = pymupdf.open(path)
    if document.page_count != expected_pages:
        raise ValueError(f"{path.name}: expected {expected_pages} pages, found {document.page_count}")
    sizes: list[list[float]] = []
    for index, page in enumerate(document):
        sizes.append([page.rect.width, page.rect.height])
        if not close(page.rect.width, A4_W_PT, 0.05) or not close(page.rect.height, A4_H_PT, 0.05):
            raise ValueError(
                f"{path.name} page {index + 1} is not A4 landscape: "
                f"{page.rect.width:.3f} x {page.rect.height:.3f} pt"
            )
    document.close()
    return {
        "pages": expected_pages,
        "page_size_points": sizes[0],
        "page_size_mm": [A4_W_MM, A4_H_MM],
    }


def render_montage(pdf_path: Path, montage_path: Path) -> dict[str, object]:
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    document = pymupdf.open(pdf_path)
    dpi = 90
    matrix = pymupdf.Matrix(dpi / 72.0, dpi / 72.0)
    rendered: list[Image.Image] = []
    for index, page in enumerate(document):
        pix = page.get_pixmap(matrix=matrix, alpha=False)
        image = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
        rendered.append(image)
    document.close()

    tile_w, tile_h = rendered[0].size
    label_h = 34
    gap = 10
    canvas = Image.new(
        "RGB",
        (GRID * tile_w + (GRID + 1) * gap, GRID * (tile_h + label_h) + (GRID + 1) * gap),
        "white",
    )
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("arial.ttf", 20)
    except OSError:
        font = ImageFont.load_default()
    for index, image in enumerate(rendered):
        row, col = divmod(index, GRID)
        x = gap + col * (tile_w + gap)
        y = gap + row * (tile_h + label_h + gap)
        draw.text((x, y), f"R{row + 1}C{col + 1} / page {index + 1}", font=font, fill=(32, 58, 100))
        canvas.paste(image, (x, y + label_h))
        draw.rectangle(
            (x, y + label_h, x + tile_w - 1, y + label_h + tile_h - 1),
            outline=(130, 140, 150),
            width=1,
        )
    canvas.save(montage_path)
    return {
        "render_dpi": dpi,
        "montage_path": str(montage_path),
        "montage_pixels": list(canvas.size),
    }


def render_guide_preview() -> str:
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    document = pymupdf.open(GUIDE_PDF)
    pix = document[0].get_pixmap(matrix=pymupdf.Matrix(150 / 72.0, 150 / 72.0), alpha=False)
    pix.save(GUIDE_PREVIEW_PNG)
    document.close()
    return str(GUIDE_PREVIEW_PNG)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    source, source_rect = validate_source()
    create_exact_tiles(source, source_rect)
    overlap_info = create_overlap_tiles(source, source_rect)
    create_guide(overlap_info)
    source.close()

    audit = {
        "source_pdf": str(SOURCE_PDF),
        "source_pages": 1,
        "source_size_points": [source_rect.width, source_rect.height],
        "source_size_mm": [A0_W_MM, A0_H_MM],
        "exact_tiles": validate_output(EXACT_PDF, 16),
        "overlap_tiles": validate_output(OVERLAP_PDF, 16),
        "overlap_geometry": overlap_info,
        "guide": validate_output(GUIDE_PDF, 1),
        "page_order": "row-major: R1C1 to R1C4, then R2, R3, R4",
    }
    audit["exact_montage"] = render_montage(EXACT_PDF, MONTAGE_PNG)
    audit["overlap_montage"] = render_montage(OVERLAP_PDF, OVERLAP_MONTAGE_PNG)
    audit["guide_preview"] = render_guide_preview()
    AUDIT_JSON.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
