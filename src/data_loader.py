"""PDF loading and text chunking utilities for CUH Mitra."""

from pathlib import Path
import re
from typing import Iterable

import fitz
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

CHUNK_SIZE = 1500
CHUNK_OVERLAP = 300

_DATE_START_RE = re.compile(r"^\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4}\b")


def _clean_cell(value: str | None) -> str:
    """Normalize whitespace inside a table cell."""
    if not value:
        return ""
    return re.sub(r"\s+", " ", value).strip()


def _is_header_row(cells: list[str]) -> bool:
    """Return True if a row is a repeated table header."""
    if len(cells) >= 4:
        c0 = cells[0].lower()
        c1 = cells[1].lower()
        c2 = cells[2].lower()
        if c0 == "date" and ("programme" in c1 or "program" in c1) and "course" in c2:
            return True
    return False


def _is_date_sheet_table(rows: list[list[str]]) -> bool:
    """Return True if the table looks like a 4-column CUH exam date sheet."""
    if not rows:
        return False
    col_counts = {len(r) for r in rows}
    if col_counts != {4}:
        return False
    for r in rows[:3]:
        if _is_header_row(r):
            return True
    return any(_DATE_START_RE.match(r[0]) for r in rows if r[0])


def _format_date_sheet_rows(
    rows: list[list[str]],
    last_date: str,
) -> tuple[list[str], str]:
    """Resolve merged Date/Time cells across blocks and format 4-column rows."""
    # Split rows into logical blocks separated by blank rows, header rows, or a new date.
    blocks: list[list[list[str]]] = []
    current_block: list[list[str]] = []

    for row in rows:
        if all(not c for c in row) or _is_header_row(row):
            if current_block:
                blocks.append(current_block)
                current_block = []
            continue

        # Start a new block if a new date begins after we already saw course rows in current_block.
        if (
            current_block
            and _DATE_START_RE.match(row[0])
            and any(r[1] or r[2] or r[3] for r in current_block)
        ):
            blocks.append(current_block)
            current_block = []

        current_block.append(row)

    if current_block:
        blocks.append(current_block)

    formatted: list[str] = []
    current_date = last_date

    for block in blocks:
        # Collect all non-empty col0 fragments in this block (handles multi-line dates
        # or dates placed in the middle of a vertically merged cell).
        date_parts = [r[0] for r in block if r[0]]
        if date_parts:
            block_date = " ".join(date_parts)
            current_date = block_date
        else:
            block_date = current_date

        for r in block:
            # Skip rows that only held wrapped fragments of col0 with no course info.
            if not (r[1] or r[2] or r[3]):
                continue
            formatted.append(
                f"Date: {block_date} | Programme: {r[1]} | Course Code: {r[2]} | Course Title: {r[3]}"
            )

    return formatted, current_date


def _format_generic_table(rows: list[list[str]]) -> list[str]:
    """Format non-date-sheet tables while forward-filling empty first columns."""
    formatted: list[str] = []
    last_col0 = ""
    for row in rows:
        if all(not c for c in row):
            continue
        if row[0]:
            last_col0 = row[0]
        elif last_col0 and any(row[1:]):
            row[0] = last_col0
        non_empty = [c for c in row if c]
        if non_empty:
            formatted.append(" | ".join(non_empty))
    return formatted


def _rect_overlaps(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> bool:
    """Return True if two (x0, y0, x1, y1) bounding boxes overlap significantly."""
    ix0 = max(a[0], b[0])
    iy0 = max(a[1], b[1])
    ix1 = min(a[2], b[2])
    iy1 = min(a[3], b[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return False
    inter_area = (ix1 - ix0) * (iy1 - iy0)
    a_area = max((a[2] - a[0]) * (a[3] - a[1]), 1e-6)
    return (inter_area / a_area) > 0.3


def _extract_page_content(page: fitz.Page, last_date: str) -> tuple[str, str]:
    """Extract page text, replacing detected tables with merged-cell-aware rows."""
    table_finder = page.find_tables()
    tables = table_finder.tables if table_finder else []

    if not tables:
        return page.get_text("text").strip(), last_date

    table_bboxes = [t.bbox for t in tables]
    non_table_parts: list[str] = []
    for block in page.get_text("blocks"):
        # block format: (x0, y0, x1, y1, text, block_no, block_type)
        if len(block) < 7 or block[6] != 0:
            continue
        bbox = (block[0], block[1], block[2], block[3])
        if any(_rect_overlaps(bbox, tb) for tb in table_bboxes):
            continue
        text = block[4].strip()
        if text:
            non_table_parts.append(text)

    table_sections: list[str] = []
    current_date = last_date

    for table in tables:
        raw_rows = table.extract()
        cleaned_rows = [[_clean_cell(cell) for cell in row] for row in raw_rows if row]
        if not cleaned_rows:
            continue

        if _is_date_sheet_table(cleaned_rows):
            formatted_rows, current_date = _format_date_sheet_rows(cleaned_rows, current_date)
        else:
            formatted_rows = _format_generic_table(cleaned_rows)

        if formatted_rows:
            table_sections.append("\n".join(formatted_rows))

    parts = non_table_parts + table_sections
    return "\n\n".join(parts).strip(), current_date


def load_and_split_pdf(file_path: str | Path) -> list[Document]:
    """Load a single PDF with table-aware extraction, normalize metadata, and split into chunks."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF file not found: {path}")

    filename = path.name
    pages: list[Document] = []
    last_date = ""

    with fitz.open(str(path)) as pdf_doc:
        for page_idx, page in enumerate(pdf_doc):
            content, last_date = _extract_page_content(page, last_date)
            if not content:
                continue
            pages.append(
                Document(
                    page_content=content,
                    metadata={
                        "source": filename,
                        "page": page_idx + 1,
                    },
                )
            )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    chunks = splitter.split_documents(pages)
    return [chunk for chunk in chunks if chunk.page_content.strip()]


def load_and_split_directory(directory: str | Path = "cuh_docs") -> list[Document]:
    """Load and split all PDF files in the given directory."""
    dir_path = Path(directory)
    if not dir_path.exists():
        raise FileNotFoundError(f"Documents directory not found: {dir_path}")

    pdf_files: Iterable[Path] = sorted(dir_path.glob("*.pdf"), key=lambda p: p.name.lower())
    all_chunks: list[Document] = []
    for pdf_path in pdf_files:
        chunks = load_and_split_pdf(pdf_path)
        print(f"Loaded {pdf_path.name}: {len(chunks)} chunks")
        all_chunks.extend(chunks)

    return all_chunks
