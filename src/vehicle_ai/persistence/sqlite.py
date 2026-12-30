"""SQLite storage for recognition events and evidence metadata."""
import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4


class SQLiteEventStore:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript("""
                CREATE TABLE IF NOT EXISTS events (
                    event_id TEXT PRIMARY KEY NOT NULL,
                    recorded_at TEXT NOT NULL,
                    metadata TEXT NOT NULL,
                    images TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS ix_events_recent ON events(recorded_at, event_id);
            """)

    def connect(self):
        # Each operation is one transaction on its own thread-local connection.
        return closing(sqlite3.connect(self.path, timeout=10, autocommit=True))

    def append(self, row):
        event = {"event_id": str(uuid4()), "recorded_at": datetime.now(timezone.utc).isoformat(), **row}
        event.pop("Ảnh xe", None)
        event.pop("Ảnh biển số", None)
        event["Xe ID"] = event.get("Biển số") or f"TRACK-{event.get('Track ID', 0)}"
        # Persist only scalar metadata. The recorder needs the original samples
        # in the returned event to write evidence files before update_images().
        meta = self._metadata(event)
        with self.connect() as db:
            db.execute("INSERT INTO events(event_id, recorded_at, metadata, images) VALUES (?, ?, ?, ?)",
                       (event["event_id"], event["recorded_at"], json.dumps(meta, ensure_ascii=False),
                        '{"detected":[],"plate":[]}'))
        return event

    def update_images(self, event_id, saved):
        with self.connect() as db:
            db.execute("UPDATE events SET images=? WHERE event_id=?",
                       (json.dumps(saved, ensure_ascii=False), event_id))

    @staticmethod
    def _metadata(event):
        # run_key: the analysis that found the vehicle; the page seeks only in that video.
        meta = {k: event.get(k, "") for k in ("Camera", "Xe ID", "Loại xe", "Hãng", "Biển số", "run_key")}
        meta.update({k: event.get(k, 0) for k in (
            "Track ID", "Xuất hiện (giây)", "Kết thúc (giây)", "Điểm hãng", "Điểm biển",
        )})
        return meta

    def update_metadata(self, event_id, event):
        """Refresh scalar columns after a merge changes plate, times or scores."""
        with self.connect() as db:
            db.execute("UPDATE events SET metadata=? WHERE event_id=?",
                       (json.dumps(self._metadata(event), ensure_ascii=False), event_id))

    @staticmethod
    def _row(event_id, recorded_at, metadata, images):
        saved = json.loads(images)
        return {"event_id": event_id, "recorded_at": recorded_at, **json.loads(metadata),
                "images": saved, **saved.get("_recognition", {})}

    def get(self, event_id):
        with self.connect() as db:
            found = db.execute("SELECT event_id, recorded_at, metadata, images FROM events WHERE event_id=?",
                               (event_id,)).fetchone()
        return self._row(*found) if found else None

    def recent(self, limit=200):
        with self.connect() as db:
            rows = db.execute("""
                SELECT event_id, recorded_at, metadata, images FROM events
                ORDER BY recorded_at DESC, event_id DESC LIMIT ?
            """, (limit,)).fetchall()
        return [self._row(*row) for row in rows]
