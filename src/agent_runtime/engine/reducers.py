from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

ReducerFn = Callable[[Mapping[str, Any]], Any]


def reduce_merge_dicts(branch_outputs: Mapping[str, Any]) -> dict[str, Any]:
    """Merges dictionaries from all parallel branches into a flat dictionary."""
    merged: dict[str, Any] = {}
    for node_id in sorted(branch_outputs.keys()):
        val = branch_outputs[node_id]
        if isinstance(val, Mapping):
            merged.update(val)
        else:
            merged[node_id] = val
    merged.setdefault("status", "completed")
    merged.setdefault("summary", f"Merged dicts from {len(branch_outputs)} branches")
    return merged


def reduce_concat_lists(branch_outputs: Mapping[str, Any]) -> dict[str, Any]:
    """Collects lists and created files from all parallel branches into a summary dict."""
    items: list[Any] = []
    created_files: list[str] = []

    for node_id in sorted(branch_outputs.keys()):
        val = branch_outputs[node_id]
        if isinstance(val, list):
            items.extend(val)
        elif isinstance(val, Mapping):
            if isinstance(val.get("items"), list):
                items.extend(val["items"])
            if isinstance(val.get("created_files"), list):
                created_files.extend(str(f) for f in val["created_files"])
                items.extend(val["created_files"])
        else:
            items.append(val)

    clean_items = list(dict.fromkeys(str(x) for x in items))
    clean_files = list(dict.fromkeys(created_files))
    if not clean_files:
        clean_files = [
            x for x in clean_items
            if " " not in x and ("/" in x or "\\" in x or "." in Path(x).name)
        ]

    return {
        "status": "completed",
        "summary": f"Successfully merged outputs from {len(branch_outputs)} parallel branches",
        "items": clean_items,
        "created_files": clean_files,
    }


def reduce_keyed_by_node(branch_outputs: Mapping[str, Any]) -> dict[str, Any]:
    """Returns a {node_id: output} mapping for all succeeded branches."""
    items = {k: branch_outputs[k] for k in sorted(branch_outputs.keys())}
    return {
        "status": "completed",
        "summary": f"Keyed outputs from {len(branch_outputs)} branches",
        "items": list(items.keys()),
        "data": items,
    }


BUILTIN_REDUCERS: dict[str, ReducerFn] = {
    "merge_dicts": reduce_merge_dicts,
    "concat_lists": reduce_concat_lists,
    "keyed_by_node": reduce_keyed_by_node,
}