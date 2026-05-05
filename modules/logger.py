"""Logging utilities for the OCR-VQA project."""

from __future__ import annotations

import logging
from pathlib import Path

from modules.runtime_utils import resolve_project_path

_LOGGERS: dict[str, logging.Logger] = {}


def setup_logger(name: str, log_file: str, level: int = logging.INFO) -> logging.Logger:
    """Create a structured logger writing to stdout and file."""
    if name in _LOGGERS:
        return _LOGGERS[name]

    Path(log_file).parent.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    stream_handler = logging.StreamHandler()
    stream_handler.setLevel(level)
    stream_handler.setFormatter(formatter)

    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setLevel(level)
    file_handler.setFormatter(formatter)

    logger.handlers.clear()
    logger.addHandler(stream_handler)
    logger.addHandler(file_handler)

    _LOGGERS[name] = logger
    return logger


def get_default_log_path(run_name: str, logs_dir: str = "logs") -> str:
    """Build default log path from run name."""
    return str(resolve_project_path(Path(logs_dir) / f"{run_name}.log"))


def log_exception(logger: logging.Logger, message: str, exc: BaseException) -> None:
    """Log an exception with traceback."""
    logger.exception("%s | exception=%s", message, repr(exc))


if __name__ == "__main__":
    logger = setup_logger("logger_smoke_test", get_default_log_path("logger_smoke_test"))
    logger.info("Logger smoke test started.")
    try:
        _ = 1 / 0
    except Exception as err:  # pragma: no cover
        log_exception(logger, "Expected smoke-test exception", err)
    logger.info("Logger smoke test completed.")
