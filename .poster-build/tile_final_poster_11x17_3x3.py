from __future__ import annotations

import json
from pathlib import Path

import pymupdf
from PIL import Image, ImageDraw, ImageFont


BUILD_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BUILD_DIR.parent
OUTPUT_DIR = PROJECT_ROOT / "output" / "pdf"
TMP_DIR = PROJECT_ROOT / "tmp" / "pdfs" / "poster_11x17_3x3"

SOURCE_PDF = OUTPUT_DIR / "Eric_Chen_CS5180_MARL_Poster_A0_full_size.pdf"
TILED_PDF = OUTPUT_DIR / "Eric_Chen_CS5180_MARL_Poster_11x17_3x3_overlap10mm.pdf"
GUIDE_PDF = OUTPUT_DIR / "Eric_Chen_CS5180_MARL_Poster_11x17_3x3_assembly_guide.pdf"
AUDIT_JSON = OUTPUT_DIR / "Eric_Chen_CS5180_MARL_Poster_11x17_3x3_audit.json"

MONTAGE_PNG = TMP_DIR / "tabloid_3x3_pages_montage.png"
ASSEMBLED_CHECK_PDF = TMP_DIR / "tabloid_3x3_reassembled_check.pdf"
ASSEMBLED_PREVIEW_PNG = TMP_DIR / "tabloid_3x3_reassembled_preview.png"
SOURCE_PREVIEW_PNG = TMP_DIR / "source_scaled_preview.png"
GUIDE_PREVIEW_PNG = TMP_DIR / "tabloid_3x3_guide_preview.png"

MM_TO_PT = 72.0 / 25.4
IN_TO_PT = 72.0
A0_W_MM = 1188.0
A0_H_MM = 840.0
PAGE_W_IN = 17.0
PAGE_H_IN = 11.0
PAGE_W_PT = PAGE_W_IN * IN_TO_PT
PAGE_H_PT = PAGE_H_IN * IN_TO_PT
PAGE_W_MM = PAGE_W_IN * 25.4
PAGE_H_MM = PAGE_H_IN * 25.4

GRID = 3
SCALE = 6.0 / 7.0
OVERLAP_MM = 10.0
SAFE_MARGIN_MM = 12.7
POSTER_W_MM = A0_W_MM * SCALE
POSTER_H_MM = A0_H_MM * SCALE
CORE_W_MM = POSTER_W_MM / GRID
CORE_H_MM = POSTER_H_MM / GRID

NAVY = (32 / 255, 58 / 255, 100 / 255)
GRAY = (80 / 255, 86 / 255, 94 / 255)
CUT_GRAY = (0.56, 0.56, 0.56)
ORANGE = (213 / 255, 94 / 255, 0 / 255)
BLUE = (0 / 255, 114 / 255, 178 / 255)


def close(actual: float, expected: float, tolerance: float = 0.25) -> bool:
    return abs(actual - expected) <= tolerance


def save_document(document: pymupdf.Document, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        destination.unlink()
    document.save(destination, garbage=4, deflate=True)
    document.close()


def validate_source() -> tuple[pymupdf.Document, pymupdf.Rect]:
    if not SOURCE_PDF.exists():
        raise FileNotFoundError(SOURCE_PDF)
    source = pymupdf.open(SOURCE_PDF)
    if source.page_count != 1:
        raise ValueError(f"Expected one source page, found {source.page_count}")
    rect = source[0].rect
    if not close(rect.width, A0_W_MM * MM_TO_PT) or not close(
        rect.height, A0_H_MM * MM_TO_PT
    ):
        raise ValueError(
            f"Source is not A0 landscape: {rect.width:.3f} x {rect.height:.3f} pt"
        )
    return source, rect


def draw_trim_boundary(page: pymupdf.Page, target: pymupdf.Rect) -> None:
    # The line sits exactly on the outer edge of the printed region. Cut through it.
    # This avoids depending on traditional crop marks that could enter the printer's
    # assumed 0.5-inch unprintable band.
    page.draw_rect(target, color=CUT_GRAY, width=0.45)

    tick = 8.0 * MM_TO_PT
    # Horizontal edge indicators are placed in the wide left/right waste margins.
    for y in (target.y0, target.y1):
        page.draw_line(
            (target.x0 - tick, y), (target.x0, y), color=CUT_GRAY, width=0.65
        )
        page.draw_line(
            (target.x1, y), (target.x1 + tick, y), color=CUT_GRAY, width=0.65
        )


def add_page_label(
    page: pymupdf.Page,
    page_number: int,
    row: int,
    col: int,
    target: pymupdf.Rect,
) -> None:
    label = pymupdf.Rect(
        14.0 * MM_TO_PT,
        PAGE_H_PT / 2.0 - 18.0 * MM_TO_PT,
        target.x0 - 7.0 * MM_TO_PT,
        PAGE_H_PT / 2.0 + 18.0 * MM_TO_PT,
    )
    page.insert_textbox(
        label,
        f"PAGE {page_number}\nR{row + 1}C{col + 1}\nTOP ^",
        fontsize=10,
        fontname="hebo",
        color=NAVY,
        align=1,
        lineheight=1.25,
    )


def add_calibration_line(page: pymupdf.Page, target: pymupdf.Rect) -> None:
    # A vertical line fits safely in the wide right carrier margin on page 5.
    x = target.x1 + (PAGE_W_PT - target.x1) / 2.0
    y0 = PAGE_H_PT / 2.0 - 50.0 * MM_TO_PT
    y1 = PAGE_H_PT / 2.0 + 50.0 * MM_TO_PT
    cap = 3.0 * MM_TO_PT
    page.draw_line((x, y0), (x, y1), color=ORANGE, width=1.5)
    page.draw_line((x - cap, y0), (x + cap, y0), color=ORANGE, width=1.5)
    page.draw_line((x - cap, y1), (x + cap, y1), color=ORANGE, width=1.5)
    page.insert_text(
        (x - 3.5 * MM_TO_PT, y0 + 34.0 * MM_TO_PT),
        "100 mm",
        fontsize=8.5,
        fontname="hebo",
        color=ORANGE,
        rotate=90,
    )


def create_tiles(
    source: pymupdf.Document, source_rect: pymupdf.Rect
) -> list[dict[str, object]]:
    output = pymupdf.open()
    core_source_w = source_rect.width / GRID
    core_source_h = source_rect.height / GRID
    source_overlap_pt = (OVERLAP_MM / SCALE) * MM_TO_PT
    placements: list[dict[str, object]] = []

    for row in range(GRID):
        for col in range(GRID):
            page_number = row * GRID + col + 1
            left_overlap_mm = OVERLAP_MM if col > 0 else 0.0
            top_overlap_mm = OVERLAP_MM if row > 0 else 0.0
            clip = pymupdf.Rect(
                col * core_source_w - (source_overlap_pt if col > 0 else 0.0),
                row * core_source_h - (source_overlap_pt if row > 0 else 0.0),
                (col + 1) * core_source_w,
                (row + 1) * core_source_h,
            )
            target_width = (CORE_W_MM + left_overlap_mm) * MM_TO_PT
            target_height = (CORE_H_MM + top_overlap_mm) * MM_TO_PT
            target = pymupdf.Rect(
                (PAGE_W_PT - target_width) / 2.0,
                (PAGE_H_PT - target_height) / 2.0,
                (PAGE_W_PT + target_width) / 2.0,
                (PAGE_H_PT + target_height) / 2.0,
            )

            page = output.new_page(width=PAGE_W_PT, height=PAGE_H_PT)
            page.show_pdf_page(target, source, 0, clip=clip, keep_proportion=True)
            draw_trim_boundary(page, target)
            add_page_label(page, page_number, row, col, target)
            if page_number == 5:
                add_calibration_line(page, target)

            margins = {
                "left": target.x0 / MM_TO_PT,
                "top": target.y0 / MM_TO_PT,
                "right": (PAGE_W_PT - target.x1) / MM_TO_PT,
                "bottom": (PAGE_H_PT - target.y1) / MM_TO_PT,
            }
            placements.append(
                {
                    "page": page_number,
                    "row": row + 1,
                    "column": col + 1,
                    "left_overlap_mm": left_overlap_mm,
                    "top_overlap_mm": top_overlap_mm,
                    "source_clip_points": [clip.x0, clip.y0, clip.x1, clip.y1],
                    "target_rect_points": [target.x0, target.y0, target.x1, target.y1],
                    "target_size_mm": [target.width / MM_TO_PT, target.height / MM_TO_PT],
                    "carrier_margins_mm": margins,
                }
            )

    save_document(output, TILED_PDF)
    return placements


def create_guide() -> None:
    doc = pymupdf.open()
    page = doc.new_page(width=PAGE_W_PT, height=PAGE_H_PT)
    page.insert_text(
        (36, 48),
        "11 x 17 poster assembly guide - 3 x 3 / 9 pages",
        fontsize=24,
        fontname="hebo",
        color=NAVY,
    )
    page.insert_text(
        (36, 72),
        "The poster itself is unchanged. Page labels and trim lines are in disposable carrier margins.",
        fontsize=11,
        fontname="helv",
        color=GRAY,
    )

    grid_x, grid_y = 43.0, 112.0
    cell_w, cell_h = 142.0, 118.0
    for row in range(GRID):
        for col in range(GRID):
            rect = pymupdf.Rect(
                grid_x + col * cell_w,
                grid_y + row * cell_h,
                grid_x + (col + 1) * cell_w,
                grid_y + (row + 1) * cell_h,
            )
            fill = (0.93, 0.97, 0.99) if (row + col) % 2 == 0 else (0.99, 0.95, 0.92)
            page.draw_rect(rect, color=NAVY, fill=fill, width=0.9)
            page.insert_textbox(
                rect + (3, 17, -3, -3),
                f"PAGE {row * GRID + col + 1}\nR{row + 1}C{col + 1}",
                fontsize=15,
                fontname="hebo",
                color=NAVY,
                align=1,
                lineheight=1.2,
            )

    text_x = 520.0
    page.insert_text((text_x, 118), "PRINT", fontsize=17, fontname="hebo", color=BLUE)
    print_text = (
        "1. Select 11 x 17 / Tabloid, landscape.\n"
        "2. Print single-sided, one page per sheet.\n"
        "3. Choose Actual Size / 100%; disable Fit.\n"
        "4. Test-print PAGE 5 first.\n"
        "5. Measure its orange line: it must be 100 mm.\n"
        "6. If correct, print pages 1-4 and 6-9."
    )
    page.insert_textbox(
        pymupdf.Rect(text_x, 136, PAGE_W_PT - 38, 305),
        print_text,
        fontsize=12.5,
        fontname="helv",
        color=GRAY,
        lineheight=1.35,
    )

    page.insert_text((text_x, 323), "TRIM + ASSEMBLE", fontsize=17, fontname="hebo", color=ORANGE)
    assembly_text = (
        "1. Cut through the thin gray rectangle around each printed region.\n"
        "2. Keep all poster image inside the line, including duplicate strips.\n"
        "3. Columns 2-3 repeat 10 mm on the LEFT.\n"
        "4. Rows 2-3 repeat 10 mm at the TOP.\n"
        "5. Align duplicated content and tape from the back.\n"
        "6. Join pages into rows first; then join the three rows."
    )
    page.insert_textbox(
        pymupdf.Rect(text_x, 341, PAGE_W_PT - 38, 520),
        assembly_text,
        fontsize=12.5,
        fontname="helv",
        color=GRAY,
        lineheight=1.35,
    )

    page.draw_rect(
        pymupdf.Rect(43, 530, PAGE_W_PT - 38, 630),
        color=BLUE,
        fill=(0.93, 0.97, 0.99),
        width=1.0,
    )
    info = (
        f"Assembled size: {POSTER_W_MM:.1f} x {POSTER_H_MM:.1f} mm "
        f"({POSTER_W_MM / 25.4:.1f} x {POSTER_H_MM / 25.4:.1f} in)\n"
        f"Scale: {SCALE * 100:.1f}% of A0 | overlap: {OVERLAP_MM:.0f} mm | order: left to right, top to bottom"
    )
    page.insert_textbox(
        pymupdf.Rect(55, 550, PAGE_W_PT - 50, 615),
        info,
        fontsize=12.5,
        fontname="hebo",
        color=NAVY,
        align=1,
        lineheight=1.25,
    )
    save_document(doc, GUIDE_PDF)


def validate_outputs() -> dict[str, object]:
    tiled = pymupdf.open(TILED_PDF)
    if tiled.page_count != 9:
        raise ValueError(f"Expected 9 tiled pages, found {tiled.page_count}")
    for index, page in enumerate(tiled):
        if not close(page.rect.width, PAGE_W_PT, 0.05) or not close(
            page.rect.height, PAGE_H_PT, 0.05
        ):
            raise ValueError(f"Page {index + 1} is not 11 x 17 landscape")
        if not page.get_text().strip():
            raise ValueError(f"Page {index + 1} has no extractable text")
    encrypted = tiled.is_encrypted
    tiled.close()

    guide = pymupdf.open(GUIDE_PDF)
    if guide.page_count != 1:
        raise ValueError("Assembly guide must have exactly one page")
    if not close(guide[0].rect.width, PAGE_W_PT, 0.05) or not close(
        guide[0].rect.height, PAGE_H_PT, 0.05
    ):
        raise ValueError("Assembly guide is not 11 x 17 landscape")
    guide.close()
    return {
        "pages": 9,
        "page_size_inches": [PAGE_W_IN, PAGE_H_IN],
        "page_size_mm": [PAGE_W_MM, PAGE_H_MM],
        "encrypted": encrypted,
    }


def reconstruct_from_tiles(placements: list[dict[str, object]]) -> None:
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    tiles = pymupdf.open(TILED_PDF)
    assembled = pymupdf.open()
    page = assembled.new_page(
        width=POSTER_W_MM * MM_TO_PT,
        height=POSTER_H_MM * MM_TO_PT,
    )
    for item in placements:
        page_number = int(item["page"])
        row = int(item["row"]) - 1
        col = int(item["column"]) - 1
        target = pymupdf.Rect(*[float(value) for value in item["target_rect_points"]])
        clip = pymupdf.Rect(
            target.x0 + float(item["left_overlap_mm"]) * MM_TO_PT,
            target.y0 + float(item["top_overlap_mm"]) * MM_TO_PT,
            target.x1,
            target.y1,
        )
        destination = pymupdf.Rect(
            col * CORE_W_MM * MM_TO_PT,
            row * CORE_H_MM * MM_TO_PT,
            (col + 1) * CORE_W_MM * MM_TO_PT,
            (row + 1) * CORE_H_MM * MM_TO_PT,
        )
        page.show_pdf_page(destination, tiles, page_number - 1, clip=clip, keep_proportion=True)
    save_document(assembled, ASSEMBLED_CHECK_PDF)
    tiles.close()


def render_page(pdf_path: Path, page_number: int, output_path: Path, dpi: int) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    document = pymupdf.open(pdf_path)
    pix = document[page_number].get_pixmap(
        matrix=pymupdf.Matrix(dpi / 72.0, dpi / 72.0), alpha=False
    )
    pix.save(output_path)
    document.close()


def render_montage() -> dict[str, object]:
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    document = pymupdf.open(TILED_PDF)
    matrix = pymupdf.Matrix(50 / 72.0, 50 / 72.0)
    images: list[Image.Image] = []
    for page in document:
        pix = page.get_pixmap(matrix=matrix, alpha=False)
        images.append(Image.frombytes("RGB", (pix.width, pix.height), pix.samples))
    document.close()

    tile_w, tile_h = images[0].size
    gap, label_h = 10, 26
    canvas = Image.new(
        "RGB",
        (GRID * tile_w + (GRID + 1) * gap, GRID * (tile_h + label_h) + (GRID + 1) * gap),
        "white",
    )
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("arial.ttf", 17)
    except OSError:
        font = ImageFont.load_default()
    for index, image in enumerate(images):
        row, col = divmod(index, GRID)
        x = gap + col * (tile_w + gap)
        y = gap + row * (tile_h + label_h + gap)
        draw.text((x, y), f"page {index + 1} / R{row + 1}C{col + 1}", font=font, fill=(32, 58, 100))
        canvas.paste(image, (x, y + label_h))
        draw.rectangle(
            (x, y + label_h, x + tile_w - 1, y + label_h + tile_h - 1),
            outline=(130, 140, 150),
            width=1,
        )
    canvas.save(MONTAGE_PNG)
    return {"render_dpi": 50, "path": str(MONTAGE_PNG), "pixels": list(canvas.size)}


def render_checks() -> dict[str, str]:
    render_page(ASSEMBLED_CHECK_PDF, 0, ASSEMBLED_PREVIEW_PNG, 110)
    source = pymupdf.open(SOURCE_PDF)
    scaled = pymupdf.open()
    page = scaled.new_page(
        width=POSTER_W_MM * MM_TO_PT,
        height=POSTER_H_MM * MM_TO_PT,
    )
    page.show_pdf_page(page.rect, source, 0, keep_proportion=True)
    source.close()
    scaled_pdf = TMP_DIR / "source_scaled_preview.pdf"
    save_document(scaled, scaled_pdf)
    render_page(scaled_pdf, 0, SOURCE_PREVIEW_PNG, 110)
    render_page(GUIDE_PDF, 0, GUIDE_PREVIEW_PNG, 110)
    return {
        "reassembled_preview": str(ASSEMBLED_PREVIEW_PNG),
        "source_preview": str(SOURCE_PREVIEW_PNG),
        "guide_preview": str(GUIDE_PREVIEW_PNG),
    }


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    source, source_rect = validate_source()
    placements = create_tiles(source, source_rect)
    source.close()
    create_guide()
    validation = validate_outputs()
    reconstruct_from_tiles(placements)
    montage = render_montage()
    previews = render_checks()

    min_margin = min(
        float(margin)
        for item in placements
        for margin in item["carrier_margins_mm"].values()
    )
    audit = {
        "source_pdf": str(SOURCE_PDF),
        "output_pdf": str(TILED_PDF),
        "guide_pdf": str(GUIDE_PDF),
        "source_size_mm": [A0_W_MM, A0_H_MM],
        "poster_scale_percent": SCALE * 100.0,
        "assembled_poster_mm": [POSTER_W_MM, POSTER_H_MM],
        "assembled_poster_inches": [POSTER_W_MM / 25.4, POSTER_H_MM / 25.4],
        "core_tile_mm": [CORE_W_MM, CORE_H_MM],
        "overlap_mm": OVERLAP_MM,
        "assumed_safe_margin_mm": SAFE_MARGIN_MM,
        "minimum_actual_carrier_margin_mm": min_margin,
        "page_order": "row-major: pages 1-3 top, 4-6 middle, 7-9 bottom",
        "validation": validation,
        "placements": placements,
        "montage": montage,
        "previews": previews,
    }
    AUDIT_JSON.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
