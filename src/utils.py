"""Shared filesystem and logging helpers used by the pipeline scripts."""
import json
import logging
from pathlib import Path
from typing import Any


def ensure_dir(path: str | Path) -> Path:
    """Create a directory (including parent directories) if needed."""
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def setup_logging(log_dir: str | Path, log_level: str = "INFO") -> None:
    """Configure console and timestamped file logging."""
    directory = ensure_dir(log_dir)
    level = getattr(logging, log_level.upper(), logging.INFO)
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    handlers.append(logging.FileHandler(directory / "experiment.log", encoding="utf-8"))
    logging.basicConfig(level=level, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s", handlers=handlers, force=True)


def save_json(data: Any, path: str | Path) -> None:
    """Write JSON data, creating its parent directory when necessary."""
    destination = Path(path)
    ensure_dir(destination.parent)
    with destination.open("w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2, default=str)

