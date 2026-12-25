"""Event repository interface and SQLite factory."""
import logging
from pathlib import Path
from typing import Protocol

from ..setting.settings import get_setting, project_dir
from .sqlite import SQLiteEventStore

__all__ = ["EventRepository", "SQLiteEventStore", "create_event_store"]


class EventRepository(Protocol):
    def append(self, row: dict) -> dict: ...
    def update_images(self, event_id: str, saved: dict) -> None: ...
    def recent(self, limit: int = 200) -> list[dict]: ...
    def get(self, event_id: str) -> dict | None: ...


def create_event_store() -> EventRepository:
    backend = str(get_setting("EVENT_STORE", "sqlite")).strip().lower()
    if backend != "sqlite":
        logging.getLogger(__name__).warning(
            "EVENT_STORE=%s chưa được hỗ trợ; dùng SQLite tại VDTC_DB_PATH.", backend)
    path = Path(get_setting("VDTC_DB_PATH", "runtime/events.sqlite3")).expanduser()
    return SQLiteEventStore(project_dir() / path)
