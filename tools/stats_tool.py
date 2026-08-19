"""Statistical analysis tool operating on tabular (CSV) data."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd


def dataframe_summary(df: pd.DataFrame) -> Dict[str, Any]:
    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    summary: Dict[str, Any] = {
        "n_rows": len(df),
        "n_cols": len(df.columns),
        "columns": list(df.columns.astype(str)),
        "numeric_columns": numeric_cols,
    }
    if numeric_cols:
        desc = df[numeric_cols].describe().round(4)
        summary["describe"] = desc.to_dict()
        if len(numeric_cols) > 1:
            summary["correlations"] = df[numeric_cols].corr().round(4).to_dict()
    return summary


def load_and_summarize_csv(path: str) -> Dict[str, Any]:
    df = pd.read_csv(path)
    return dataframe_summary(df)


def top_n_by_column(path: str, column: str, n: int = 5, ascending: bool = False) -> List[Dict[str, Any]]:
    df = pd.read_csv(path)
    if column not in df.columns:
        return []
    subset = df.sort_values(by=column, ascending=ascending).head(n)
    return subset.to_dict(orient="records")
