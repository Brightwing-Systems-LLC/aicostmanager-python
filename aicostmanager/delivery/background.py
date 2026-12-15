from __future__ import annotations

import logging
import os
import queue
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import httpx

from ..config_manager import ConfigManager
from .base import Delivery, DeliveryConfig, DeliveryType

DropHandler = Callable[[List[Dict[str, Any]], str, Optional[BaseException]], None]

# The /track endpoint rejects a request carrying more records than this.
SERVER_MAX_BATCH_SIZE = 1000

_STOP = object()


def _default_config() -> DeliveryConfig:
    from ..ini_manager import IniManager

    ini_manager = IniManager(IniManager.resolve_path(None))
    ini_dir = Path(ini_manager.ini_path).resolve().parent

    def _get(option: str, default: str | None = None) -> str | None:
        return ini_manager.get_option("tracker", option) or os.getenv(option, default)

    return DeliveryConfig(
        ini_manager=ini_manager,
        aicm_api_key=os.getenv("AICM_API_KEY"),
        aicm_api_base=_get("AICM_API_BASE", "https://aicostmanager.com"),
        aicm_api_url=_get("AICM_API_URL", "/api/v1"),
        timeout=float(_get("AICM_TIMEOUT", "10.0")),
        log_file=_get("AICM_LOG_FILE", str(ini_dir / "aicm.log")),
        log_level=_get("AICM_LOG_LEVEL"),
    )


class BackgroundDelivery(Delivery):
    """Non-blocking, in-memory delivery that sends records in batches.

    ``enqueue`` never waits on the network: it puts the record on a bounded
    in-memory queue and returns. One worker thread takes whatever has
    accumulated (up to ``max_batch_size`` records) and sends it to ``/track``
    in a single request, so throughput grows with load instead of being capped
    at one round trip per record.

    Records are lost, never retried later, when the queue is full, when a
    batch still fails after ``max_attempts``, or when they are still queued at
    ``stop`` past its timeout. Each loss is passed to ``on_drop`` as
    ``(payloads, reason, error)`` with ``reason`` one of ``"queue_full"``,
    ``"delivery_failed"`` or ``"abandoned"``. Use :class:`PersistentDelivery`
    when records must survive a restart.
    """

    type = DeliveryType.BACKGROUND

    def __init__(
        self,
        config: DeliveryConfig | None = None,
        *,
        maxsize: int = 10000,
        max_batch_size: int = 500,
        max_attempts: int = 3,
        on_drop: DropHandler | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        if not 1 <= max_batch_size <= SERVER_MAX_BATCH_SIZE:
            raise ValueError(
                f"max_batch_size must be between 1 and {SERVER_MAX_BATCH_SIZE}"
            )
        super().__init__(config or _default_config(), logger=logger)
        self.maxsize = maxsize
        self.max_batch_size = max_batch_size
        self.max_attempts = max_attempts
        self.on_drop = on_drop
        self._total_sent = 0
        self._total_dropped = 0
        self._counter_lock = threading.Lock()
        self._init_process_state()

    def _init_process_state(self) -> None:
        self._pid = os.getpid()
        self._queue: queue.Queue[Any] = queue.Queue(maxsize=self.maxsize)
        self._worker: threading.Thread | None = None
        self._worker_lock = threading.Lock()
        self._stopped = False

    def _reset_after_fork(self) -> None:
        # The parent's worker thread does not exist in a forked child, and its
        # httpx connection pool must not be shared across processes.
        self._client = httpx.Client(timeout=self.timeout, transport=self._transport)
        self._init_process_state()

    def _make_worker(self, target: Callable[[], None]) -> threading.Thread:
        """Return the (unstarted) worker thread. Override to use another Thread class."""
        return threading.Thread(
            target=target, name="aicm-background-delivery", daemon=True
        )

    def _ensure_worker(self) -> None:
        if self._worker is not None:
            return
        with self._worker_lock:
            if self._worker is None:
                worker = self._make_worker(self._run)
                worker.start()
                self._worker = worker

    def _enqueue(self, payload: Dict[str, Any]) -> int:
        if os.getpid() != self._pid:
            self._reset_after_fork()
        if self._stopped:
            self._drop([payload], "abandoned", None)
            return self._queue.qsize()
        self._ensure_worker()
        try:
            self._queue.put_nowait(payload)
        except queue.Full:
            self._drop([payload], "queue_full", None)
        return self._queue.qsize()

    def _next_batch(self) -> List[Any]:
        batch = [self._queue.get()]
        while len(batch) < self.max_batch_size and batch[-1] is not _STOP:
            try:
                batch.append(self._queue.get_nowait())
            except queue.Empty:
                break
        return batch

    def _run(self) -> None:
        while True:
            batch = self._next_batch()
            payloads = [item for item in batch if item is not _STOP]
            try:
                if payloads:
                    self._send(payloads)
            except Exception as exc:  # pragma: no cover - defensive
                self.logger.exception("Background delivery worker error: %s", exc)
            finally:
                for _ in batch:
                    self._queue.task_done()
            if len(payloads) < len(batch):
                return

    def _send(self, payloads: List[Dict[str, Any]]) -> None:
        try:
            data = self._post_with_retry(
                {self._body_key: payloads}, max_attempts=self.max_attempts
            )
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code if exc.response is not None else None
            if status in (400, 422) and len(payloads) > 1:
                # A request-level validation error rejects every record in the
                # batch; resend one by one so only the invalid ones are lost.
                for payload in payloads:
                    self._send([payload])
                return
            self._drop(payloads, "delivery_failed", exc)
            return
        except Exception as exc:
            self._drop(payloads, "delivery_failed", exc)
            return
        with self._counter_lock:
            self._total_sent += len(payloads)
        if self._limits_enabled() and isinstance(data, dict):
            tl_data = data.get("triggered_limits")
            if tl_data:
                try:
                    cfg = ConfigManager(ini_path=self.ini_manager.ini_path, load=True)
                    cfg.write_triggered_limits(tl_data)
                except Exception as exc:  # pragma: no cover - defensive
                    self.logger.error("Triggered limits update failed: %s", exc)

    def _drop(
        self,
        payloads: List[Dict[str, Any]],
        reason: str,
        error: BaseException | None,
    ) -> None:
        with self._counter_lock:
            self._total_dropped += len(payloads)
        if self.on_drop is not None:
            try:
                self.on_drop(payloads, reason, error)
                return
            except Exception:
                self.logger.exception("on_drop handler failed")
        self.logger.warning(
            "Dropped %d AICM record(s): reason=%s error=%s",
            len(payloads),
            reason,
            error,
        )

    def drain(self, timeout: float | None = None) -> bool:
        """Wait until every queued record has been sent or dropped.

        Returns ``False`` if ``timeout`` seconds pass first.
        """
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._queue.all_tasks_done:
            while self._queue.unfinished_tasks:
                if deadline is None:
                    self._queue.all_tasks_done.wait()
                    continue
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._queue.all_tasks_done.wait(remaining)
        return True

    def stop(self, timeout: float | None = 10.0) -> None:
        """Send what is queued (waiting up to ``timeout``), then shut down.

        Records still queued after ``timeout`` are reported as ``"abandoned"``.
        Records enqueued after ``stop`` are dropped the same way.
        """
        if self._stopped or os.getpid() != self._pid:
            return
        self._stopped = True
        worker = self._worker
        if worker is not None:
            self.drain(timeout)
            leftover: List[Dict[str, Any]] = []
            while True:
                try:
                    item = self._queue.get_nowait()
                except queue.Empty:
                    break
                self._queue.task_done()
                if item is not _STOP:
                    leftover.append(item)
            if leftover:
                self._drop(leftover, "abandoned", None)
            self._queue.put(_STOP)
            worker.join(timeout)
        self._client.close()

    def queued(self) -> int:
        return self._queue.qsize()

    def stats(self) -> Dict[str, Any]:
        with self._counter_lock:
            return {
                "queued": self._queue.qsize(),
                "total_sent": self._total_sent,
                "total_dropped": self._total_dropped,
            }
