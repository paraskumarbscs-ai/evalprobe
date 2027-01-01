"""SQLite persistence store for benchmark runs and per-case scores."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from evalprobe.errors import StoreError
from evalprobe.models import EvalSummary


class EvalStore:
    """Persistent SQLite history store for evaluation runs and per-case diagnostics."""

    def __init__(self, db_path: str | Path = "evalprobe.db") -> None:
        self.db_path = str(db_path)
        try:
            if self.db_path != ":memory:":
                Path(self.db_path).expanduser().resolve().parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(self.db_path)
            self._conn.row_factory = sqlite3.Row
            if self.db_path != ":memory:":
                self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA foreign_keys=ON")
            self._init_schema()
        except sqlite3.Error as exc:
            raise StoreError(f"Failed to open evaluation store at {self.db_path}: {exc}") from exc

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS runs (
                run_id TEXT PRIMARY KEY,
                suite_name TEXT NOT NULL,
                model_name TEXT NOT NULL,
                mode TEXT NOT NULL,
                sample_count INTEGER NOT NULL,
                metrics_json TEXT NOT NULL,
                gate_passed INTEGER NOT NULL,
                gate_failures_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS case_results (
                run_id TEXT NOT NULL,
                seq INTEGER NOT NULL,
                case_id TEXT NOT NULL,
                scores_json TEXT NOT NULL,
                PRIMARY KEY (run_id, case_id),
                FOREIGN KEY (run_id) REFERENCES runs(run_id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_runs_suite_created
            ON runs (suite_name, created_at DESC);
            """
        )
        self._conn.commit()

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        if getattr(self, "_conn", None) is not None:
            self._conn.close()

    def __enter__(self) -> EvalStore:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def save_run(self, summary: EvalSummary) -> None:
        """Persist an EvalSummary and its per-case scores atomically."""
        try:
            with self._conn:
                self._conn.execute(
                    """
                    INSERT OR REPLACE INTO runs (
                        run_id, suite_name, model_name, mode, sample_count,
                        metrics_json, gate_passed, gate_failures_json, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        summary.run_id,
                        summary.suite_name,
                        summary.model_name,
                        summary.mode,
                        summary.sample_count,
                        json.dumps(summary.metrics, sort_keys=True),
                        1 if summary.gate_passed else 0,
                        json.dumps(list(summary.gate_failures)),
                        summary.created_at,
                    ),
                )
                self._conn.execute("DELETE FROM case_results WHERE run_id = ?", (summary.run_id,))
                rows = [
                    (
                        summary.run_id,
                        idx,
                        str(item.get("case_id", f"case-{idx}")),
                        json.dumps(item, sort_keys=True),
                    )
                    for idx, item in enumerate(summary.case_scores)
                ]
                self._conn.executemany(
                    "INSERT INTO case_results (run_id, seq, case_id, scores_json) VALUES (?, ?, ?, ?)",
                    rows,
                )
        except sqlite3.Error as exc:
            raise StoreError(f"Failed to save run {summary.run_id!r}: {exc}") from exc

    def get_run(self, run_id: str) -> EvalSummary:
        """Load a previously saved EvalSummary by run_id."""
        try:
            row = self._conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
            if row is None:
                raise StoreError(f"Run {run_id!r} not found in store")
            case_rows = self._conn.execute(
                "SELECT scores_json FROM case_results WHERE run_id = ? ORDER BY seq ASC",
                (run_id,),
            ).fetchall()
        except sqlite3.Error as exc:
            raise StoreError(f"Failed to load run {run_id!r}: {exc}") from exc

        return EvalSummary(
            run_id=row["run_id"],
            suite_name=row["suite_name"],
            model_name=row["model_name"],
            mode=row["mode"],
            sample_count=int(row["sample_count"]),
            metrics=json.loads(row["metrics_json"]),
            case_scores=tuple(json.loads(r["scores_json"]) for r in case_rows),
            gate_passed=bool(row["gate_passed"]),
            gate_failures=tuple(json.loads(row["gate_failures_json"])),
            created_at=row["created_at"],
        )

    def list_runs(
        self,
        *,
        suite_name: str | None = None,
        model_name: str | None = None,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        """List recent evaluation runs ordered newest first."""
        if limit <= 0:
            raise StoreError(f"limit must be >= 1, got {limit!r}")
        clauses: list[str] = []
        params: list[Any] = []
        if suite_name is not None:
            clauses.append("suite_name = ?")
            params.append(suite_name)
        if model_name is not None:
            clauses.append("model_name = ?")
            params.append(model_name)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"""
            SELECT run_id, suite_name, model_name, mode, sample_count,
                   metrics_json, gate_passed, created_at
            FROM runs {where}
            ORDER BY created_at DESC, rowid DESC
            LIMIT ?
        """
        params.append(limit)
        try:
            rows = self._conn.execute(sql, params).fetchall()
        except sqlite3.Error as exc:
            raise StoreError(f"Failed to list runs: {exc}") from exc

        return [
            {
                "run_id": row["run_id"],
                "suite_name": row["suite_name"],
                "model_name": row["model_name"],
                "mode": row["mode"],
                "sample_count": int(row["sample_count"]),
                "metrics": json.loads(row["metrics_json"]),
                "gate_passed": bool(row["gate_passed"]),
                "created_at": row["created_at"],
            }
            for row in rows
        ]

    def delete_run(self, run_id: str) -> bool:
        """Delete a run and its per-case records; returns True if a row was removed."""
        try:
            with self._conn:
                cur = self._conn.execute("DELETE FROM runs WHERE run_id = ?", (run_id,))
                return cur.rowcount > 0
        except sqlite3.Error as exc:
            raise StoreError(f"Failed to delete run {run_id!r}: {exc}") from exc
