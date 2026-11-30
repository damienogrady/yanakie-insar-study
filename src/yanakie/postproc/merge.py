"""Merge same-geometry stacks from several windows into one track (catalogue level only).

The pair ids are kept (they stay unique and keep the per-pair cache keys valid); only the
``window``/``stack_id`` columns are rewritten, and the origin of every pair is recorded.
"""

from __future__ import annotations

from typing import Any

import pandas as pd


def merge_stacks(
    cat: pd.DataFrame,
    qa: dict[str, Any],
    sources: list[tuple[str, str]],
    new_window: str,
    new_stack: str,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Return ``(catalogue_v2, provenance)`` with the QA-passing source pairs under a new track.

    Source rows (any QA decision) are removed from the catalogue; QA-passing ones are re-added
    under ``new_window``/``new_stack`` with ``window_origin``/``stack_origin`` columns. Raises if
    the same (date_ref, date_sec) appears in two sources or if a source has no rows.
    """
    key = cat.window.astype(str) + "/" + cat.stack_id.astype(str)
    src_keys = [f"{w}/{s}" for w, s in sources]
    src = cat[key.isin(src_keys)]
    for k in src_keys:
        if not (key == k).any():
            raise ValueError(f"source {k} has no catalogue rows")
    merged = src[src.pair_id.map(lambda p: qa.get(p, {}).get("decision") == "pass")].copy()
    dup = merged.duplicated(["date_ref", "date_sec"], keep=False)
    if dup.any():
        raise ValueError(f"{int(dup.sum())} pairs appear in more than one source window")
    merged["window_origin"] = merged.window
    merged["stack_origin"] = merged.stack_id
    merged["window"] = new_window
    merged["stack_id"] = new_stack
    merged = merged.sort_values(["date_ref", "date_sec"])
    rest = cat[~key.isin(src_keys)].copy()
    rest["window_origin"] = rest.window
    rest["stack_origin"] = rest.stack_id
    out = pd.concat([rest, merged], ignore_index=True)
    prov = {
        "new_window": new_window,
        "new_stack": new_stack,
        "sources": src_keys,
        "n_pairs_merged": len(merged),
        "n_source_pairs_total": len(src),
        "n_excluded_by_qa": len(src) - len(merged),
        "per_source": {
            k: int(((merged.window_origin + "/" + merged.stack_origin) == k).sum())
            for k in src_keys
        },
        "pairs": [
            {
                "pair_id": r.pair_id,
                "window_origin": r.window_origin,
                "stack_origin": r.stack_origin,
                "sha256": r.sha256,
            }
            for r in merged.itertuples()
        ],
    }
    return out, prov
