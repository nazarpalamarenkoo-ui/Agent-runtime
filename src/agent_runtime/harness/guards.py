from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

READ_OPS: frozenset[str] = frozenset({"read", "read_range", "read_outline"})
WRITE_OPS: frozenset[str] = frozenset({"write_file", "patch", "edit_lines"})
PLANNER_DOCS: frozenset[str] = frozenset({"contract.json", "architecture.md", "project_status.md"})


def normalize_rel_path(path: str) -> str:
    return path.strip().replace("\\", "/").lstrip("./").lower()


class HarnessGuards:
    def __init__(
        self,
        *,
        max_reads_per_path: int = 2,
        read_only_nudge_threshold: int = 2,
        read_only_stop_threshold: int = 4,
        expected_paths: Sequence[str] = (),
    ) -> None:
        self.max_reads_per_path = max_reads_per_path
        self.read_only_nudge_threshold = read_only_nudge_threshold
        self.read_only_stop_threshold = read_only_stop_threshold
        self.expected_paths = {normalize_rel_path(path) for path in expected_paths if path.strip()}
        self.expected_path_display = {
            normalize_rel_path(path): path.strip().replace("\\", "/").lstrip("./")
            for path in expected_paths if path.strip()
        }
        self.read_paths: set[str] = set()
        self.read_count_per_path: dict[str, int] = {}
        self.missing_paths: set[str] = set()
        self.pending_creation_paths: set[str] = set()
        self.blocked_call_signatures: set[str] = set()
        self.blocked_action_attempts: int = 0
        self.consecutive_read_only_steps: int = 0

    def register_blocked_call(self, signature: str) -> bool:
        """Return True for a repeated blocked call or after three blocked attempts without progress."""
        repeated = signature in self.blocked_call_signatures
        self.blocked_call_signatures.add(signature)
        self.blocked_action_attempts += 1
        return repeated or self.blocked_action_attempts >= 3

    def seed_evidence(self, evidence: Sequence[Any]) -> None:
        for ev in evidence:
            ev_src = getattr(ev, "source", None)
            if isinstance(ev_src, str) and ev_src.strip():
                self.read_paths.add(normalize_rel_path(ev_src))

    def seed_missing_expected_paths(self, workspace_dir: Path | None) -> None:
        """Mark assigned deliverables absent at node start so reads cannot become a search loop."""
        if workspace_dir is None:
            return
        try:
            ws_root = workspace_dir.resolve()
        except OSError:
            return
        for path_key, rel_path in self.expected_path_display.items():
            try:
                candidate = (ws_root / rel_path).resolve()
                if candidate.is_relative_to(ws_root) and not candidate.is_file():
                    self.pending_creation_paths.add(path_key)
            except (OSError, ValueError):
                continue

    def is_blocked_read(self, tool: str, operation: str, args: Mapping[str, Any]) -> bool:
        if tool != "fs" or operation not in READ_OPS or not isinstance(args.get("path"), str):
            return False
        norm = normalize_rel_path(str(args["path"]))
        return norm in self.missing_paths or self.read_count_per_path.get(norm, 0) >= self.max_reads_per_path

    def check_read_guard(self, tool: str, operation: str, args: Mapping[str, Any]) -> str | None:
        if tool != "fs" or operation not in READ_OPS or not isinstance(args.get("path"), str):
            return None
        rel = str(args["path"]).strip().replace("\\", "/").lstrip("./")
        norm = rel.lower()
        if norm in self.missing_paths:
            return (
                f"[Read Loop Guard]: File '{rel}' was already confirmed NOT to exist on disk. "
                "Do NOT read it again — create it directly using 'fs__write_file'!"
            )
        prev_reads = self.read_count_per_path.get(norm, 0)
        if prev_reads >= self.max_reads_per_path:
            return (
                f"[Read Loop Guard]: You have already read '{rel}' {prev_reads} times without modifying it. "
                "Stop re-reading existing files and immediately write your assigned deliverables using 'fs__write_file' or 'fs__patch'!"
            )
        return None

    def check_missing_file_recovery(
        self,
        tool: str,
        operation: str,
        args: Mapping[str, Any],
    ) -> str | None:
        if not self.pending_creation_paths:
            return None
        if tool != "fs" or operation not in (*READ_OPS, *WRITE_OPS) or not isinstance(args.get("path"), str):
            return None
        target = normalize_rel_path(str(args["path"]))
        if target not in self.pending_creation_paths or operation == "write_file":
            return None
        missing = self.expected_path_display.get(target, target)
        return (
            "[Missing Deliverable Recovery]: This assigned file is absent from the workspace. "
            f"Create '{missing}' directly with fs__write_file; do not try another read or patch on that path. "
            "You may inspect existing files needed to implement it."
        )

    def build_missing_file_nudge(self) -> str | None:
        missing = [self.expected_path_display.get(path, path) for path in sorted(self.pending_creation_paths)]
        if not missing:
            return None
        return (
            "ASSIGNED FILES ABSENT AT NODE START: " + ", ".join(missing[:12])
            + ". Create each with fs__write_file; read existing context only when it helps implement them."
        )

    def check_read_before_write_guard(
        self,
        tool: str,
        operation: str,
        args: Mapping[str, Any],
        workspace_dir: Path | None,
    ) -> str | None:
        if tool != "fs" or operation != "write_file" or workspace_dir is None:
            return None
        if not isinstance(args.get("path"), str):
            return None
        rel = str(args["path"]).strip().replace("\\", "/").lstrip("./")
        norm = rel.lower()
        if norm in PLANNER_DOCS or norm in self.read_paths:
            return None
        ws_root = workspace_dir.resolve()
        try:
            cand = (ws_root / rel).resolve()
            if cand.is_relative_to(ws_root) and cand.is_file():
                existing_bytes = cand.stat().st_size
                if existing_bytes > 2048:
                    return (
                        f"[ReadBeforeWrite Guard]: File '{rel}' already exists on disk ({existing_bytes} bytes), "
                        "and you have NOT inspected it yet. Call 'fs__read' or 'fs__read_range' first, "
                        "or use 'fs__patch' / 'fs__edit_lines' for targeted edits."
                    )
        except Exception:
            pass
        return None

    def record_success(
        self,
        tool: str,
        operation: str,
        args: Mapping[str, Any],
        *,
        is_mutation: bool = False,
        is_check: bool = False,
    ) -> bool:
        if is_mutation or is_check:
            self.blocked_action_attempts = 0
            self.blocked_call_signatures.clear()
        if tool == "fs" and isinstance(args.get("path"), str):
            norm = normalize_rel_path(str(args["path"]))
            if operation in READ_OPS:
                self.read_paths.add(norm)
                self.read_count_per_path[norm] = self.read_count_per_path.get(norm, 0) + 1
            elif operation in WRITE_OPS:
                self.read_paths.add(norm)
                self.read_count_per_path.pop(norm, None)
                self.missing_paths.discard(norm)
                self.pending_creation_paths.discard(norm)
        return is_mutation or is_check

    def record_error(
        self,
        tool: str,
        operation: str,
        args: Mapping[str, Any],
        err_msg: str,
    ) -> tuple[str, bool]:
        if tool == "fs" and operation in READ_OPS and "FILE_NOT_FOUND" in err_msg:
            if isinstance(args.get("path"), str):
                missing_path = normalize_rel_path(str(args["path"]))
                self.missing_paths.add(missing_path)
                if missing_path in self.expected_paths:
                    self.pending_creation_paths.add(missing_path)
            hinted = (
                f"{err_msg}\n[Hint]: This file does not exist on disk yet. "
                "Do NOT call fs__read on it again. If it is an assigned deliverable, create it now "
                "with 'fs__write_file' before doing more inspection."
            )
            return hinted, True
        return err_msg, False

    def end_step(self, *, step_had_progress: bool) -> None:
        self.consecutive_read_only_steps = 0 if step_had_progress else (self.consecutive_read_only_steps + 1)

    def build_read_only_nudge(self) -> str | None:
        if self.consecutive_read_only_steps < self.read_only_nudge_threshold:
            return None
        return (
            f"ACTION REQUIRED: You have spent {self.consecutive_read_only_steps} consecutive steps only reading/listing files "
            "without writing any code. Stop inspecting and immediately call 'fs__write_file' to create your missing deliverables now!"
        )
