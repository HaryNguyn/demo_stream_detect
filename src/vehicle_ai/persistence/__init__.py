"""Event repository interface and SQLite factory."""
from pathlib import Path
from typing import Protocol

from ..settings import get_setting, project_dir
from .sqlite import SQLiteEventStore

__all__ = ["EventRepository", "SQLiteEventStore", "create_event_store"]


class EventRepository(Protocol):
    def append(self, row: dict) -> dict: ...
    def update_images(self, event_id: str, saved: dict) -> None: ...
    def recent(self, limit: int = 200) -> list[dict]: ...


def create_event_store() -> EventRepository:
    path = Path(get_setting("VDTC_DB_PATH", "runtime/events.sqlite3")).expanduser()
    return SQLiteEventStore(project_dir() / path)
