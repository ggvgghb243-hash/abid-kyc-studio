"""Centralized structured logging and privacy-aware diagnostic reporting."""
from __future__ import annotations

import logging
import os
import re
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Callable

from abid_kyc_studio.core.constants import APP_NAME, APP_VERSION, get_logs_dir

LOG_CATEGORIES = (
    "application",
    "installation",
    "dependency",
    "emulator",
    "ai",
)


class _UISignalHandler(logging.Handler):
    """Forward formatted log records to registered UI callbacks."""

    def __init__(self, category: str, callback: Callable[[str, str], None]) -> None:
        super().__init__()
        self.category = category
        self.callback = callback

    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = self.format(record)
            self.callback(self.category, msg)
        except Exception:
            pass


class LogManager:
    """Manage category-specific rotating log files and safe diagnostic exports."""

    def __init__(self, logs_dir: Path | None = None) -> None:
        self.logs_dir = logs_dir or get_logs_dir()
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self._logger_prefix = "abid_kyc_studio" if logs_dir is None else f"abid_kyc_studio.custom.{id(self)}"
        self._loggers: dict[str, logging.Logger] = {}
        self._subscribers: list[Callable[[str, str], None]] = []
        self._formatter = logging.Formatter(
            "%(asctime)s [%(levelname)s] [%(name)s] %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        self._init_loggers()

    def _init_loggers(self) -> None:
        for category in LOG_CATEGORIES:
            logger = logging.getLogger(f"{self._logger_prefix}.{category}")
            logger.setLevel(logging.DEBUG)
            logger.propagate = False
            if not logger.handlers:
                file_path = self.logs_dir / f"{category}.log"
                fh = RotatingFileHandler(
                    file_path,
                    maxBytes=1_500_000,
                    backupCount=3,
                    encoding="utf-8",
                )
                fh.setFormatter(self._formatter)
                logger.addHandler(fh)

                ui_handler = _UISignalHandler(category, self._dispatch)
                ui_handler.setFormatter(self._formatter)
                logger.addHandler(ui_handler)
            self._loggers[category] = logger

    def _dispatch(self, category: str, message: str) -> None:
        for cb in list(self._subscribers):
            try:
                cb(category, message)
            except Exception:
                pass

    def subscribe(self, callback: Callable[[str, str], None]) -> None:
        """Subscribe a listener to live log lines."""
        if callback not in self._subscribers:
            self._subscribers.append(callback)

    def unsubscribe(self, callback: Callable[[str, str], None]) -> None:
        """Remove a live log listener."""
        if callback in self._subscribers:
            self._subscribers.remove(callback)

    def get_logger(self, category: str = "application") -> logging.Logger:
        """Return the logger for the given category."""
        if category not in self._loggers:
            return self._loggers["application"]
        return self._loggers[category]

    def read_log(self, category: str = "application", max_lines: int = 500) -> str:
        """Read recent log lines for display in the UI."""
        log_file = self.logs_dir / f"{category}.log"
        if not log_file.exists():
            return ""
        try:
            lines = log_file.read_text(encoding="utf-8", errors="replace").splitlines()
            return "\n".join(lines[-max_lines:])
        except OSError as exc:
            return f"Failed to read log file: {exc}"

    def clear_logs(self) -> None:
        """Truncate all managed log files."""
        for category in LOG_CATEGORIES:
            log_file = self.logs_dir / f"{category}.log"
            if log_file.exists():
                try:
                    log_file.write_text("", encoding="utf-8")
                except OSError:
                    pass

    @staticmethod
    def redact_sensitive_text(text: str) -> str:
        """Scrub usernames, home directory paths, and potential token strings."""
        username = os.environ.get("USERNAME") or os.environ.get("USER") or ""
        redacted = text
        if username:
            redacted = re.sub(
                rf"(?i)(C:\\Users\\){re.escape(username)}",
                r"\1<USER>",
                redacted,
            )
            redacted = redacted.replace(str(Path.home()), "<USER_HOME>")
        redacted = re.sub(r"(?i)(token|password|secret|api[_-]?key)\s*[:=]\s*\S+", r"\1=<REDACTED>", redacted)
        return redacted

    def export_diagnostic_report(
        self,
        destination: Path,
        system_summary: dict[str, str],
        redact: bool = True,
    ) -> Path:
        """Export a combined diagnostic report without private images or secrets."""
        lines = [
            f"=== {APP_NAME} Diagnostic Report ===",
            f"Version: {APP_VERSION}",
            f"Generated (UTC): {datetime.now(timezone.utc).isoformat()}",
            "",
            "--- System Summary ---",
        ]
        for k, v in system_summary.items():
            lines.append(f"{k}: {v}")

        for category in LOG_CATEGORIES:
            lines.append("")
            lines.append(f"--- {category.upper()} LOG (tail 250) ---")
            content = self.read_log(category, max_lines=250)
            lines.append(content or "(empty)")

        report = "\n".join(lines)
        if redact:
            report = self.redact_sensitive_text(report)

        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(report, encoding="utf-8")
        return destination


_DEFAULT_LOG_MANAGER: LogManager | None = None


def get_log_manager() -> LogManager:
    """Return singleton LogManager instance."""
    global _DEFAULT_LOG_MANAGER
    if _DEFAULT_LOG_MANAGER is None:
        _DEFAULT_LOG_MANAGER = LogManager()
    return _DEFAULT_LOG_MANAGER
