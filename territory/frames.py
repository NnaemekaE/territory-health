"""Missing values as None.

pandas 3 stores a missing string as NaN, and NaN is truthy in Python, so `if value:` on a
missing string is True. Frames that code reads row by row go through `objectify`, which turns
every missing string into None; single values go through `nonempty`.
"""

from __future__ import annotations

from typing import Any

import pandas as pd


def nonempty(x: Any) -> str | None:
    """The string itself when it is a non-empty string, otherwise None."""
    return x if isinstance(x, str) and x else None


def objectify(df: pd.DataFrame) -> pd.DataFrame:
    """String and object columns as object dtype with None for missing values."""
    out = df.copy()
    for col in out.columns:
        s = out[col]
        if isinstance(s.dtype, pd.StringDtype) or s.dtype == object:
            out[col] = pd.Series(
                [None if _missing(v) else v for v in s.tolist()], index=s.index, dtype=object
            )
    return out


def _missing(v: Any) -> bool:
    if v is None:
        return True
    if isinstance(v, float) and v != v:
        return True
    return v is pd.NA or v is pd.NaT
