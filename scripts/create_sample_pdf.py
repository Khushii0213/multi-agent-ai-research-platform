"""
Generates a minimal, valid multi-page PDF sample document by hand-writing raw
PDF syntax (no external PDF-authoring dependency required). Used only to
produce the bundled sample data; the platform itself reads PDFs via pypdf.
"""
from __future__ import annotations

import textwrap
from pathlib import Path

OUTPUT_PATH = Path(__file__).resolve().parent.parent / "data" / "sample_docs" / "renewable_energy_paper.pdf"

TITLE = "Advances in Renewable Energy Storage: A Research Summary"

PARAGRAPHS = [
    "Abstract. Grid-scale energy storage is a critical enabling technology for "
    "the continued expansion of variable renewable energy sources such as solar "
    "and wind. This summary reviews recent advances in lithium-ion, flow "
    "battery, and thermal storage technologies, and discusses their "
    "implications for grid reliability and decarbonization strategy.",

    "1. Introduction. As solar and wind capacity has grown, the variability of "
    "these sources has created new challenges for grid operators seeking to "
    "maintain reliability while reducing reliance on fossil-fuel peaking "
    "plants. Energy storage systems address this variability by shifting "
    "generation to periods of higher demand.",

    "2. Lithium-Ion Storage. Lithium-ion battery costs have fallen by roughly "
    "89 percent between 2010 and 2023, driven primarily by manufacturing scale "
    "in the electric vehicle industry. Grid-scale lithium-ion deployments now "
    "provide multi-hour storage duration and fast response times suitable for "
    "frequency regulation as well as peak shaving.",

    "3. Flow Batteries. Vanadium redox flow batteries offer longer cycle life "
    "and better suitability for long-duration storage (eight or more hours) "
    "compared with lithium-ion, though at higher upfront capital cost per "
    "kilowatt-hour. Flow batteries are increasingly deployed alongside solar "
    "farms that require extended evening discharge.",

    "4. Thermal Storage. Molten-salt and other thermal storage systems, often "
    "paired with concentrated solar power plants, can provide many hours of "
    "dispatchable capacity and are particularly cost-effective at very large "
    "scale, though siting requirements are more restrictive than for battery "
    "systems.",

    "5. Grid Integration Findings. Studies consistently find that combining "
    "diverse storage durations (short-duration lithium-ion for frequency "
    "response, medium-duration flow batteries, and long-duration thermal "
    "storage) produces more resilient and cost-effective grids than relying on "
    "a single storage technology.",

    "6. Conclusion. Continued cost declines across all three storage "
    "categories, combined with supportive policy frameworks, are expected to "
    "make storage-backed renewable generation cost-competitive with fossil "
    "fuel generation in most major markets before the end of the decade.",
]


def _escape(text: str) -> str:
    return text.replace("\\", r"\\").replace("(", r"\(").replace(")", r"\)")


def _wrap_paragraph(text: str, width: int = 92):
    return textwrap.wrap(text, width=width)


def build_pages(title: str, paragraphs, lines_per_page: int = 42):
    all_lines = [title, ""]
    for p in paragraphs:
        all_lines.extend(_wrap_paragraph(p))
        all_lines.append("")
    pages = []
    for i in range(0, len(all_lines), lines_per_page):
        pages.append(all_lines[i : i + lines_per_page])
    return pages or [[""]]


def make_content_stream(lines) -> bytes:
    ops = ["BT", "/F1 11 Tf", "12 TL", "50 760 Td"]
    for i, line in enumerate(lines):
        if i == 0:
            ops.append(f"({_escape(line)}) Tj")
        else:
            ops.append("T*")
            ops.append(f"({_escape(line)}) Tj")
    ops.append("ET")
    stream = "\n".join(ops).encode("latin-1", errors="replace")
    return stream


def build_pdf(title: str, paragraphs) -> bytes:
    pages_lines = build_pages(title, paragraphs)
    n_pages = len(pages_lines)

    objects = []  # list of bytes, 1-indexed by position + 1

    # Object 1: Catalog (added later, needs pages ref)
    # Object 2: Pages (added later)
    # Font object
    font_obj_num = 3 + n_pages * 2  # placeholder, computed after page objects

    page_obj_nums = list(range(3, 3 + n_pages))
    content_obj_nums = list(range(3 + n_pages, 3 + 2 * n_pages))
    font_obj_num = 3 + 2 * n_pages

    catalog = b"<< /Type /Catalog /Pages 2 0 R >>"
    kids = " ".join(f"{num} 0 R" for num in page_obj_nums)
    pages_obj = f"<< /Type /Pages /Kids [{kids}] /Count {n_pages} >>".encode("latin-1")

    body_objects = {1: catalog, 2: pages_obj}

    for idx in range(n_pages):
        page_num = page_obj_nums[idx]
        content_num = content_obj_nums[idx]
        page_dict = (
            f"<< /Type /Page /Parent 2 0 R /Resources << /Font << /F1 {font_obj_num} 0 R >> >> "
            f"/MediaBox [0 0 612 792] /Contents {content_num} 0 R >>"
        ).encode("latin-1")
        body_objects[page_num] = page_dict

        stream = make_content_stream(pages_lines[idx])
        content_obj = (
            f"<< /Length {len(stream)} >>\nstream\n".encode("latin-1")
            + stream
            + b"\nendstream"
        )
        body_objects[content_num] = content_obj

    font_obj = b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"
    body_objects[font_obj_num] = font_obj

    # Serialize in object-number order
    max_obj = max(body_objects.keys())
    buf = bytearray()
    buf += b"%PDF-1.4\n"
    offsets = {}
    for num in range(1, max_obj + 1):
        offsets[num] = len(buf)
        content = body_objects.get(num, b"<< >>")
        buf += f"{num} 0 obj\n".encode("latin-1")
        buf += content
        buf += b"\nendobj\n"

    xref_offset = len(buf)
    buf += f"xref\n0 {max_obj + 1}\n".encode("latin-1")
    buf += b"0000000000 65535 f \n"
    for num in range(1, max_obj + 1):
        buf += f"{offsets[num]:010d} 00000 n \n".encode("latin-1")

    buf += b"trailer\n"
    buf += f"<< /Size {max_obj + 1} /Root 1 0 R >>\n".encode("latin-1")
    buf += b"startxref\n"
    buf += f"{xref_offset}\n".encode("latin-1")
    buf += b"%%EOF"
    return bytes(buf)


def main():
    pdf_bytes = build_pdf(TITLE, PARAGRAPHS)
    OUTPUT_PATH.write_bytes(pdf_bytes)
    print(f"Wrote {OUTPUT_PATH} ({len(pdf_bytes)} bytes)")


if __name__ == "__main__":
    main()
