from __future__ import annotations

import json
from pathlib import Path

import pymupdf
from PIL import Image, ImageDraw, ImageFont


BUILD_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BUILD_DIR.parent
OUTPUT_DIR = PROJECT_ROOT / "output" / "poster"

FULL_PDF = OUTPUT_DIR / "Eric_Chen_CS5180_MARL_Poster_full_size.pdf"
TILED_PDF = OUTPUT_DIR / "Eric_Chen_CS5180_MARL_Poster_A4_tiles_4x4.pdf"
GUIDE_PDF = OUTPUT_DIR / "Eric_Chen_CS5180_MARL_Poster_print_guide.pdf"
GUIDE_PNG = OUTPUT_DIR / "Eric_Chen_CS5180_MARL_Poster_print_guide.png"
TILE_RENDER_DIR = BUILD_DIR / "tile-renders"
TILE_MONTAGE = OUTPUT_DIR / "Eric_Chen_CS5180_MARL_Poster_A4_tiles_montage.png"
PDF_AUDIT = OUTPUT_DIR / "poster_pdf_audit.json"

MM_TO_PT = 72.0 / 25.4
POSTER_W = 1188.0 * MM_TO_PT
POSTER_H = 840.0 * MM_TO_PT
A4_LANDSCAPE_W = 297.0 * MM_TO_PT
A4_LANDSCAPE_H = 210.0 * MM_TO_PT


def assert_close(actual: float, expected: float, tolerance: float, name: str) -> None:
    if abs(actual - expected) > tolerance:
        raise ValueError(f"{name}: expected {expected:.4f}, found {actual:.4f}")


def tile_poster() -> dict[str, object]:
    source = pymupdf.open(FULL_PDF)
    if source.page_count != 1:
        raise ValueError(f"Full-size poster must be one page, found {source.page_count}")

    source_rect = source[0].rect
    assert_close(source_rect.width, POSTER_W, 0.2, "poster width")
    assert_close(source_rect.height, POSTER_H, 0.2, "poster height")

    output = pymupdf.open()
    for row in range(4):
        for col in range(4):
            page = output.new_page(width=A4_LANDSCAPE_W, height=A4_LANDSCAPE_H)
            clip = pymupdf.Rect(
                col * A4_LANDSCAPE_W,
                row * A4_LANDSCAPE_H,
                (col + 1) * A4_LANDSCAPE_W,
                (row + 1) * A4_LANDSCAPE_H,
            )
            page.show_pdf_page(page.rect, source, 0, clip=clip)

    if TILED_PDF.exists():
        TILED_PDF.unlink()
    output.save(TILED_PDF, garbage=4, deflate=True)
    output.close()
    source.close()

    check = pymupdf.open(TILED_PDF)
    if check.page_count != 16:
        raise ValueError(f"Tiled poster must have 16 pages, found {check.page_count}")
    for index, page in enumerate(check):
        assert_close(page.rect.width, A4_LANDSCAPE_W, 0.05, f"tile {index + 1} width")
        assert_close(page.rect.height, A4_LANDSCAPE_H, 0.05, f"tile {index + 1} height")
    check.close()

    return {
        "full_pdf_pages": 1,
        "full_pdf_size_points": [source_rect.width, source_rect.height],
        "tile_pdf_pages": 16,
        "tile_size_points": [A4_LANDSCAPE_W, A4_LANDSCAPE_H],
    }


def create_print_guide() -> None:
    doc = pymupdf.open()
    page = doc.new_page(width=A4_LANDSCAPE_W, height=A4_LANDSCAPE_H)
    navy = (23 / 255, 50 / 255, 77 / 255)
    blue = (0 / 255, 114 / 255, 178 / 255)
    orange = (213 / 255, 94 / 255, 0 / 255)
    gray = (90 / 255, 96 / 255, 104 / 255)

    page.insert_text((38, 46), "CS 5180 MARL Poster - A4 Assembly Guide", fontsize=22, fontname="helv", color=navy)
    page.insert_text(
        (38, 72),
        "Poster: 1188 x 840 mm | 16 A4 landscape sheets | 4 columns x 4 rows",
        fontsize=11,
        fontname="helv",
        color=gray,
    )

    grid_x, grid_y = 42.0, 102.0
    cell_w, cell_h = 82.0, 58.0
    for row in range(4):
        for col in range(4):
            rect = pymupdf.Rect(
                grid_x + col * cell_w,
                grid_y + row * cell_h,
                grid_x + (col + 1) * cell_w,
                grid_y + (row + 1) * cell_h,
            )
            fill = (0.93, 0.97, 0.99) if (row + col) % 2 == 0 else (0.99, 0.95, 0.92)
            page.draw_rect(rect, color=navy, fill=fill, width=0.8)
            label = f"R{row + 1}C{col + 1}\npage {row * 4 + col + 1}"
            page.insert_textbox(rect, label, fontsize=11, fontname="hebo", color=navy, align=1)

    info_x = 405.0
    page.insert_text((info_x, 112), "Print settings", fontsize=17, fontname="hebo", color=blue)
    settings = [
        "1. Paper: A4 landscape (297 x 210 mm)",
        "2. Scale: Actual Size / 100%",
        "3. Disable Fit, Shrink, and Scale to printable area",
        "4. Print pages 1-16 in normal order",
        "5. Assemble left to right, then top to bottom",
        "6. Butt sheet edges together; poster content stays clear of seams",
    ]
    y = 138.0
    for line in settings:
        page.insert_text((info_x, y), line, fontsize=11.5, fontname="helv", color=gray)
        y += 23.0

    page.insert_text((info_x, 294), "100 mm calibration mark", fontsize=14, fontname="hebo", color=orange)
    line_y = 326.0
    line_x1 = info_x
    line_x2 = info_x + 100.0 * MM_TO_PT
    page.draw_line((line_x1, line_y), (line_x2, line_y), color=orange, width=2.0)
    page.draw_line((line_x1, line_y - 7), (line_x1, line_y + 7), color=orange, width=2.0)
    page.draw_line((line_x2, line_y - 7), (line_x2, line_y + 7), color=orange, width=2.0)
    page.insert_text((info_x, line_y + 22), "Measure after printing: this line must be exactly 100 mm.", fontsize=10.5, fontname="helv", color=gray)

    warning = pymupdf.Rect(info_x, 382, A4_LANDSCAPE_W - 38, 486)
    page.draw_rect(warning, color=orange, fill=(1.0, 0.95, 0.90), width=1.0)
    page.insert_textbox(
        warning + (10, 9, -10, -9),
        "Important: the tile PDF has no overlap because 4 x A4 exactly equals 1188 x 840 mm. "
        "Many desktop printers leave an unprinted border; that border falls inside the poster's white tile-safe zones. "
        "For edge-to-edge output, use a borderless printer or a print shop.",
        fontsize=11.5,
        fontname="helv",
        color=navy,
        align=0,
    )

    page.insert_text(
        (38, A4_LANDSCAPE_H - 34),
        "Use the full-size PDF for a print shop; use the 16-page tile PDF for A4 assembly.",
        fontsize=10.5,
        fontname="helv",
        color=gray,
    )

    if GUIDE_PDF.exists():
        GUIDE_PDF.unlink()
    doc.save(GUIDE_PDF, garbage=4, deflate=True)
    pix = page.get_pixmap(matrix=pymupdf.Matrix(140 / 72, 140 / 72), alpha=False)
    pix.save(GUIDE_PNG)
    doc.close()


def render_tiles_and_montage() -> dict[str, object]:
    TILE_RENDER_DIR.mkdir(parents=True, exist_ok=True)
    for old in TILE_RENDER_DIR.glob("tile_*.png"):
        old.unlink()

    doc = pymupdf.open(TILED_PDF)
    tile_paths: list[Path] = []
    matrix = pymupdf.Matrix(105 / 72, 105 / 72)
    for index, page in enumerate(doc):
        row, col = divmod(index, 4)
        path = TILE_RENDER_DIR / f"tile_R{row + 1}C{col + 1}.png"
        page.get_pixmap(matrix=matrix, alpha=False).save(path)
        tile_paths.append(path)
    doc.close()

    sample = Image.open(tile_paths[0]).convert("RGB")
    thumb_w, thumb_h = 900, round(900 * sample.height / sample.width)
    label_h = 42
    gap = 16
    montage = Image.new(
        "RGB",
        (4 * thumb_w + 5 * gap, 4 * (thumb_h + label_h) + 5 * gap),
        "white",
    )
    draw = ImageDraw.Draw(montage)
    try:
        font = ImageFont.truetype("arial.ttf", 26)
    except OSError:
        font = ImageFont.load_default()

    for index, path in enumerate(tile_paths):
        row, col = divmod(index, 4)
        image = Image.open(path).convert("RGB")
        image.thumbnail((thumb_w, thumb_h), Image.Resampling.LANCZOS)
        x = gap + col * (thumb_w + gap)
        y = gap + row * (thumb_h + label_h + gap)
        draw.text((x, y), f"R{row + 1}C{col + 1} / page {index + 1}", font=font, fill=(23, 50, 77))
        montage.paste(image, (x, y + label_h))
        draw.rectangle((x, y + label_h, x + image.width - 1, y + label_h + image.height - 1), outline=(130, 140, 150), width=2)

    montage.save(TILE_MONTAGE, quality=95)
    return {
        "rendered_tile_count": len(tile_paths),
        "tile_render_dimensions_pixels": [sample.width, sample.height],
        "montage_dimensions_pixels": [montage.width, montage.height],
    }


def main() -> None:
    if not FULL_PDF.exists():
        raise FileNotFoundError(FULL_PDF)
    audit = tile_poster()
    create_print_guide()
    audit.update(render_tiles_and_montage())
    audit["full_pdf"] = str(FULL_PDF)
    audit["tiled_pdf"] = str(TILED_PDF)
    audit["guide_pdf"] = str(GUIDE_PDF)
    audit["tile_montage"] = str(TILE_MONTAGE)
    PDF_AUDIT.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
