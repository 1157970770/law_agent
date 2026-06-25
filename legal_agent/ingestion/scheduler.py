"""Background scheduler for periodic KB refresh.

Runs in a daemon thread within the Streamlit process. On each tick:
  1. Scans source files for changes (MD5 comparison vs manifest)
  2. If changes detected, auto-ingests affected files
  3. Clears related Redis cache entries

The scheduler communicates with the Streamlit UI via a shared
status dict (`scheduler_status`) that the main thread reads.
"""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Shared status dict — read by Streamlit main thread
scheduler_status: dict[str, Any] = {
    "running": False,
    "last_check": None,
    "last_changes": None,       # list of changed file paths
    "last_ingest_result": None,  # success/error message
    "total_checks": 0,
}


def _run_refresh_cycle(source_dir: str, categories: list[str] | None) -> dict[str, Any]:
    """Execute one refresh check cycle.

    Returns a result dict with keys: 'changed', 'ingested', 'errors'.
    Does NOT raise — all errors are caught and reported.
    """
    from legal_agent.ingestion.manifest import load_manifest, save_manifest, detect_changes

    result: dict[str, Any] = {"changed": [], "ingested": [], "errors": []}

    manifest_path = str(Path(source_dir).parent / "data" / "kb_manifest.json")
    manifest = load_manifest(manifest_path)

    if not manifest.get("files"):
        logger.debug("Scheduler: empty manifest, skipping check")
        return result

    # Detect changes
    changes = detect_changes(manifest, source_dir, categories=categories)
    changed_files = changes["new"] + changes["changed"] + changes["deleted"]

    if not changed_files:
        return result

    logger.info("Scheduler: %d file(s) changed — triggering incremental ingest", len(changed_files))
    result["changed"] = changed_files

    # Run incremental ingestion for changed files only
    incremental = set(changes["new"] + changes["changed"])
    try:
        import scripts.ingest as ingest_module
        ingest_module.ingest_incremental(
            source_dir=source_dir,
            categories=categories,
            incremental=incremental,
        )
        result["ingested"] = changed_files

        # Clear affected cache entries
        try:
            from legal_agent.cache.redis_cache import cache
            cache.invalidate_kb()
        except Exception:
            logger.debug("Cache invalidation skipped (Redis unavailable)", exc_info=True)

    except Exception as e:
        logger.exception("Scheduler: incremental ingest failed")
        result["errors"].append(str(e))

    return result


class KBRefreshScheduler:
    """Background scheduler for periodic knowledge base refresh.

    Usage:
        scheduler = KBRefreshScheduler(source_dir="./Chinese-Laws")
        scheduler.start()
        # ... app runs ...
        scheduler.stop()
    """

    def __init__(
        self,
        source_dir: str = "Chinese-Laws",
        categories: list[str] | None = None,
        interval_minutes: int = 30,
    ):
        self._source_dir = source_dir
        self._categories = categories
        self._interval = max(interval_minutes, 1) * 60  # convert to seconds
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        """Start the background refresh thread."""
        if self.running:
            logger.warning("Scheduler already running")
            return

        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._loop,
            name="kb-refresh-scheduler",
            daemon=True,
        )
        self._thread.start()
        scheduler_status["running"] = True
        logger.info(
            "KB refresh scheduler started (interval=%d min, categories=%s)",
            self._interval // 60, self._categories,
        )

    def stop(self) -> None:
        """Stop the background refresh thread."""
        if not self.running:
            return
        self._stop_event.set()
        self._thread = None
        scheduler_status["running"] = False
        logger.info("KB refresh scheduler stopped")

    def _loop(self) -> None:
        """Main scheduler loop — runs in background thread."""
        # First check after 10s (let app finish startup)
        time.sleep(10)

        while not self._stop_event.is_set():
            try:
                scheduler_status["last_check"] = time.strftime("%H:%M:%S")
                scheduler_status["total_checks"] += 1

                result = _run_refresh_cycle(self._source_dir, self._categories)

                if result["changed"]:
                    scheduler_status["last_changes"] = result["changed"]
                    scheduler_status["last_ingest_result"] = (
                        f"Ingested {len(result['ingested'])} file(s)"
                    )
                    if result["errors"]:
                        scheduler_status["last_ingest_result"] += (
                            f" ({len(result['errors'])} error(s))"
                        )

            except Exception:
                logger.exception("Scheduler refresh cycle failed")

            # Sleep in small increments so we can respond to stop quickly
            self._sleep_interruptible(self._interval)

    def _sleep_interruptible(self, total_seconds: int) -> None:
        """Sleep with periodic wake-ups to check stop event."""
        chunk = min(total_seconds, 10)
        elapsed = 0
        while elapsed < total_seconds and not self._stop_event.is_set():
            time.sleep(chunk)
            elapsed += chunk
