"""Logs structurés (JSON sur une ligne) et mesure de durée par agent."""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

_CONFIGURED = False


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S"),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        extra = getattr(record, "data", None)
        if isinstance(extra, dict):
            payload.update(extra)
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False, default=str)


def configure_logging(level: int = logging.INFO) -> None:
    global _CONFIGURED
    if _CONFIGURED:
        return
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger("visioninspect")
    root.setLevel(level)
    root.addHandler(handler)
    root.propagate = False
    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(f"visioninspect.{name}")


@contextmanager
def agent_step(logger: logging.Logger, agent: str, **inputs: Any) -> Iterator[dict[str, Any]]:
    """Journalise le début/fin d'un agent avec sa durée.

    Le dictionnaire renvoyé peut être complété avec un résumé des sorties.
    Ne jamais y placer de données sensibles (clés, contenu brut des images).
    """
    outputs: dict[str, Any] = {}
    start = time.perf_counter()
    logger.info("agent_start", extra={"data": {"agent": agent, "inputs": inputs}})
    try:
        yield outputs
    except Exception as exc:
        logger.error(
            "agent_error",
            extra={
                "data": {
                    "agent": agent,
                    "duration_ms": round((time.perf_counter() - start) * 1000, 1),
                    "error": str(exc),
                }
            },
        )
        raise
    logger.info(
        "agent_end",
        extra={
            "data": {
                "agent": agent,
                "duration_ms": round((time.perf_counter() - start) * 1000, 1),
                "outputs": outputs,
            }
        },
    )
