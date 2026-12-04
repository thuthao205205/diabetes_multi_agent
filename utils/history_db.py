import json
import sqlite3
from pathlib import Path
from typing import Any

from config.config import APP_DB_PATH
from utils.health_profile import HealthProfile
from utils.helpers import utc_now_iso


class HistoryDB:
    """SQLite persistence for HealthProfile, Prediction history, and Chat sessions."""

    def __init__(self, db_path: Path = APP_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_tables()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_tables(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS health_profiles (
                    profile_id TEXT PRIMARY KEY,
                    data_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS prediction_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    profile_id TEXT NOT NULL,
                    input_json TEXT NOT NULL,
                    result_json TEXT NOT NULL,
                    model_version TEXT,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS chat_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    metadata_json TEXT,
                    created_at TEXT NOT NULL
                );
                """
            )

    def save_health_profile(self, profile: HealthProfile) -> None:
        profile.updated_at = utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO health_profiles (profile_id, data_json, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(profile_id) DO UPDATE SET
                    data_json = excluded.data_json,
                    updated_at = excluded.updated_at
                """,
                (profile.profile_id, profile.model_dump_json(), profile.updated_at),
            )

    def get_health_profile(self, profile_id: str = "default") -> HealthProfile | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT data_json FROM health_profiles WHERE profile_id = ?",
                (profile_id,),
            ).fetchone()
        if not row:
            return None
        return HealthProfile.model_validate_json(row["data_json"])

    def save_prediction(
        self,
        input_data: dict[str, Any],
        result_data: dict[str, Any],
        profile_id: str = "default",
    ) -> int:
        created_at = utc_now_iso()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO prediction_history (profile_id, input_json, result_json, model_version, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    profile_id,
                    json.dumps(input_data, ensure_ascii=False),
                    json.dumps(result_data, ensure_ascii=False),
                    result_data.get("model_version"),
                    created_at,
                ),
            )
            return int(cur.lastrowid)

    def get_prediction_history(
        self, profile_id: str = "default", limit: int = 50
    ) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, profile_id, input_json, result_json, model_version, created_at
                FROM prediction_history
                WHERE profile_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (profile_id, limit),
            ).fetchall()
        return [
            {
                "id": r["id"],
                "profile_id": r["profile_id"],
                "input_data": json.loads(r["input_json"]),
                "result": json.loads(r["result_json"]),
                "model_version": r["model_version"],
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    def save_chat_message(
        self,
        session_id: str,
        role: str,
        content: str,
        metadata: dict[str, Any] | None = None,
    ) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO chat_history (session_id, role, content, metadata_json, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    role,
                    content,
                    json.dumps(metadata or {}, ensure_ascii=False),
                    utc_now_iso(),
                ),
            )
            return int(cur.lastrowid)

    def get_chat_history(self, session_id: str, limit: int = 100) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, session_id, role, content, metadata_json, created_at
                FROM chat_history
                WHERE session_id = ?
                ORDER BY id ASC
                LIMIT ?
                """,
                (session_id, limit),
            ).fetchall()
        return [
            {
                "id": r["id"],
                "session_id": r["session_id"],
                "role": r["role"],
                "content": r["content"],
                "metadata": json.loads(r["metadata_json"] or "{}"),
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    def delete_chat_session(self, session_id: str) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM chat_history WHERE session_id = ?", (session_id,))

    def clear_prediction_history(self, profile_id: str = "default") -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM prediction_history WHERE profile_id = ?", (profile_id,))

    def delete_prediction(self, prediction_id: int) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM prediction_history WHERE id = ?", (prediction_id,))

    def list_chat_sessions(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT session_id, COUNT(*) AS message_count, MAX(created_at) AS last_updated
                FROM chat_history
                GROUP BY session_id
                ORDER BY last_updated DESC
                """
            ).fetchall()
        return [
            {
                "session_id": r["session_id"],
                "message_count": int(r["message_count"]),
                "last_updated": r["last_updated"],
            }
            for r in rows
        ]
