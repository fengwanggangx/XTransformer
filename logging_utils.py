"""Append selected training output to a project-local daily UTF-8 log."""

import builtins
from datetime import datetime
import os
from pathlib import Path


LOG_DIR = Path(__file__).resolve().parent / "logs"
DISABLE_FILE_LOG_ENV = "XTRANSFORMER_DISABLE_FILE_LOG"
FILE_LOGGING_ENABLED = True


def _file_logging_enabled():
    if not FILE_LOGGING_ENABLED:
        return False
    value = os.environ.get(DISABLE_FILE_LOG_ENV, "").strip().lower()
    return value not in ("1", "true", "yes", "on")


def _append_log_lines(lines):
    if not lines or not _file_logging_enabled():
        return
    now = datetime.now()
    timestamp = f"[{now:%Y-%m-%d %H:%M:%S}]"
    try:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        with (LOG_DIR / f"{now:%Y%m%d}.log").open("a", encoding="utf-8") as stream:
            for line in lines:
                stream.write(f"{timestamp} {line}\n")
    except OSError:
        # Never fail training if the log directory is read-only or unavailable.
        return


def log_print(*values, **kwargs):
    builtins.print(*values, **kwargs)
    text = kwargs.get("sep", " ").join(str(value) for value in values)
    # Keep validation metrics, but leave frequent training loss lines on screen.
    if text.startswith("step=") and " eval_loss=" not in text:
        return
    _append_log_lines((text,))


def log_block(lines, **kwargs):
    for line in lines:
        builtins.print(line, **kwargs)
    _append_log_lines(lines)
