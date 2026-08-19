"""
Document loaders for PDF, DOCX, TXT, Markdown, and CSV files.

Every loader returns a list of `RawDocument` (usually one, except CSV which
can optionally be split per-row-group) with plain text content plus metadata
that flows through chunking, retrieval, and citation.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd


@dataclass
class RawDocument:
    doc_id: str
    title: str
    text: str
    source_path: str
    doc_type: str
    metadata: Dict[str, Any] = field(default_factory=dict)


def _doc_id_from_path(path: Path) -> str:
    return path.stem.lower().replace(" ", "_")


def load_txt(path: Path) -> List[RawDocument]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    return [RawDocument(_doc_id_from_path(path), path.stem, text, str(path), "txt")]


def load_markdown(path: Path) -> List[RawDocument]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    return [RawDocument(_doc_id_from_path(path), path.stem, text, str(path), "markdown")]


def load_pdf(path: Path) -> List[RawDocument]:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    pages_text = []
    for i, page in enumerate(reader.pages):
        try:
            content = page.extract_text() or ""
        except Exception:
            content = ""
        if content.strip():
            pages_text.append(f"[page {i + 1}]\n{content}")
    text = "\n\n".join(pages_text)
    return [RawDocument(_doc_id_from_path(path), path.stem, text, str(path), "pdf",
                         metadata={"num_pages": len(reader.pages)})]


def load_docx(path: Path) -> List[RawDocument]:
    import docx  # python-docx

    document = docx.Document(str(path))
    parts = []
    for para in document.paragraphs:
        if para.text.strip():
            parts.append(para.text)
    for table in document.tables:
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells]
            if any(cells):
                parts.append(" | ".join(cells))
    text = "\n".join(parts)
    return [RawDocument(_doc_id_from_path(path), path.stem, text, str(path), "docx")]


def load_csv(path: Path, max_rows_per_doc: int = 40) -> List[RawDocument]:
    df = pd.read_csv(path)
    docs: List[RawDocument] = []
    summary_lines = [
        f"CSV dataset '{path.stem}' with {len(df)} rows and columns: {', '.join(df.columns.astype(str))}."
    ]
    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    if numeric_cols:
        desc = df[numeric_cols].describe().round(2)
        for col in numeric_cols:
            summary_lines.append(
                f"Column '{col}': mean={desc.loc['mean', col]}, min={desc.loc['min', col]}, "
                f"max={desc.loc['max', col]}, std={desc.loc['std', col]}."
            )
    docs.append(
        RawDocument(
            f"{_doc_id_from_path(path)}_summary",
            f"{path.stem} (summary)",
            "\n".join(summary_lines),
            str(path),
            "csv",
            metadata={"kind": "summary", "n_rows": len(df), "columns": list(df.columns.astype(str))},
        )
    )
    # Row-chunk documents so the retriever can surface specific records too.
    for start in range(0, len(df), max_rows_per_doc):
        chunk_df = df.iloc[start : start + max_rows_per_doc]
        text = chunk_df.to_csv(index=False)
        docs.append(
            RawDocument(
                f"{_doc_id_from_path(path)}_rows_{start}",
                f"{path.stem} (rows {start}-{start + len(chunk_df) - 1})",
                text,
                str(path),
                "csv",
                metadata={"kind": "rows", "row_start": start, "row_end": start + len(chunk_df) - 1},
            )
        )
    return docs


LOADERS = {
    ".txt": load_txt,
    ".md": load_markdown,
    ".markdown": load_markdown,
    ".pdf": load_pdf,
    ".docx": load_docx,
    ".csv": load_csv,
}


def load_document(path: Path) -> List[RawDocument]:
    suffix = path.suffix.lower()
    loader = LOADERS.get(suffix)
    if loader is None:
        raise ValueError(f"Unsupported file type: {suffix} ({path})")
    return loader(path)


def load_directory(directory: Path) -> List[RawDocument]:
    docs: List[RawDocument] = []
    for path in sorted(Path(directory).glob("**/*")):
        if path.is_file() and path.suffix.lower() in LOADERS:
            try:
                docs.extend(load_document(path))
            except Exception as exc:  # pragma: no cover - defensive
                print(f"[loader] failed to load {path}: {exc}")
    return docs
