import json
import threading
import time

import httpx
import pytest

from aicostmanager import Tracker
from aicostmanager.delivery import BackgroundDelivery, DeliveryConfig
from aicostmanager.ini_manager import IniManager


class Server:
    """Mock /track endpoint that records each request body and can be held."""

    def __init__(self, status=201, hold=False, reject=None):
        self.requests = []
        self.status = status
        self.reject = reject
        self.release = threading.Event()
        if not hold:
            self.release.set()
        self.entered = threading.Event()

    def handler(self, request: httpx.Request) -> httpx.Response:
        tracked = json.loads(request.read().decode())["tracked"]
        self.entered.set()
        self.release.wait(5)
        self.requests.append(tracked)
        if self.reject and any(self.reject(p) for p in tracked):
            return httpx.Response(422, json={"detail": "invalid"})
        return httpx.Response(
            self.status, json={"results": [], "triggered_limits": {}}
        )

    @property
    def delivered(self):
        return [p for body in self.requests for p in body]


def make_delivery(tmp_path, server, **kwargs):
    cfg = DeliveryConfig(
        ini_manager=IniManager(str(tmp_path / "aicm.ini")),
        aicm_api_key="sk-test",
        aicm_api_base="https://example.com",
        aicm_api_url="",
        transport=httpx.MockTransport(server.handler),
    )
    return BackgroundDelivery(cfg, **kwargs)


def record(i):
    return {"service_key": "openai::gpt-4o", "response_id": f"r{i}", "usage": {}}


def test_records_queued_behind_a_slow_request_go_out_in_one_batch(tmp_path):
    server = Server(hold=True)
    delivery = make_delivery(tmp_path, server)

    delivery.enqueue(record(0))
    assert server.entered.wait(2)
    for i in range(1, 50):
        delivery.enqueue(record(i))
    server.release.set()

    assert delivery.drain(5)
    assert [len(body) for body in server.requests] == [1, 49]
    assert [p["response_id"] for p in server.delivered] == [
        f"r{i}" for i in range(50)
    ]
    assert delivery.stats() == {"queued": 0, "total_sent": 50, "total_dropped": 0}
    delivery.stop()


def test_enqueue_does_not_wait_for_the_network(tmp_path):
    server = Server(hold=True)
    delivery = make_delivery(tmp_path, server)

    started = time.monotonic()
    for i in range(100):
        delivery.enqueue(record(i))
    assert time.monotonic() - started < 0.5

    server.release.set()
    assert delivery.drain(5)
    delivery.stop()


def test_batches_respect_max_batch_size(tmp_path):
    server = Server(hold=True)
    delivery = make_delivery(tmp_path, server, max_batch_size=10)

    delivery.enqueue(record(0))
    assert server.entered.wait(2)
    for i in range(1, 26):
        delivery.enqueue(record(i))
    server.release.set()

    assert delivery.drain(5)
    assert [len(body) for body in server.requests] == [1, 10, 10, 5]
    delivery.stop()


def test_full_queue_drops_the_record_and_reports_it(tmp_path):
    server = Server(hold=True)
    drops = []
    delivery = make_delivery(
        tmp_path, server, maxsize=2, on_drop=lambda p, r, e: drops.append((p, r, e))
    )

    delivery.enqueue(record(0))
    assert server.entered.wait(2)
    delivery.enqueue(record(1))
    delivery.enqueue(record(2))
    delivery.enqueue(record(3))

    assert drops == [([record(3)], "queue_full", None)]
    server.release.set()
    assert delivery.drain(5)
    assert len(server.delivered) == 3
    assert delivery.stats()["total_dropped"] == 1
    delivery.stop()


def test_failed_batch_is_reported_with_every_record(tmp_path):
    server = Server(status=500)
    drops = []
    delivery = make_delivery(
        tmp_path,
        server,
        max_attempts=1,
        on_drop=lambda p, r, e: drops.append((p, r, e)),
    )

    delivery.enqueue(record(0))
    assert delivery.drain(5)

    assert len(drops) == 1
    payloads, reason, error = drops[0]
    assert payloads == [record(0)]
    assert reason == "delivery_failed"
    assert isinstance(error, httpx.HTTPStatusError)
    delivery.stop()


def test_a_rejected_batch_is_resent_one_by_one_so_only_bad_records_are_lost(
    tmp_path,
):
    server = Server(hold=True, reject=lambda p: p.get("bad"))
    drops = []
    delivery = make_delivery(
        tmp_path, server, on_drop=lambda p, r, e: drops.append((p, r, e))
    )

    delivery.enqueue(record(0))
    assert server.entered.wait(2)
    delivery.enqueue(record(1))
    delivery.enqueue({**record(2), "bad": True})
    delivery.enqueue(record(3))
    server.release.set()

    assert delivery.drain(5)
    accepted = [
        body[0]["response_id"]
        for body in server.requests
        if len(body) == 1 and not body[0].get("bad")
    ]
    assert accepted == ["r0", "r1", "r3"]
    assert [(p[0]["response_id"], r) for p, r, _ in drops] == [
        ("r2", "delivery_failed")
    ]
    assert delivery.stats()["total_sent"] == 3
    delivery.stop()


def test_stop_sends_what_is_queued(tmp_path):
    server = Server()
    delivery = make_delivery(tmp_path, server)
    for i in range(5):
        delivery.enqueue(record(i))

    delivery.stop()

    assert len(server.delivered) == 5
    assert delivery._client.is_closed


def test_stop_reports_records_it_could_not_send_in_time(tmp_path):
    server = Server(hold=True)
    drops = []
    delivery = make_delivery(
        tmp_path, server, on_drop=lambda p, r, e: drops.append((p, r, e))
    )
    delivery.enqueue(record(0))
    assert server.entered.wait(2)
    delivery.enqueue(record(1))
    delivery.enqueue(record(2))

    stopper = threading.Thread(target=delivery.stop, kwargs={"timeout": 0.2})
    stopper.start()
    time.sleep(0.4)
    server.release.set()
    stopper.join(5)

    assert [(p, r) for p, r, _ in drops] == [([record(1), record(2)], "abandoned")]


def test_records_enqueued_after_stop_are_reported(tmp_path):
    server = Server()
    drops = []
    delivery = make_delivery(
        tmp_path, server, on_drop=lambda p, r, e: drops.append((p, r, e))
    )
    delivery.stop()

    delivery.enqueue(record(0))

    assert drops == [([record(0)], "abandoned", None)]
    assert server.requests == []


def test_a_forked_child_starts_its_own_worker(tmp_path):
    server = Server()
    delivery = make_delivery(tmp_path, server)
    delivery.enqueue(record(0))
    assert delivery.drain(5)
    parent_worker = delivery._worker

    delivery._pid = -1  # as seen from a child process after fork
    delivery.enqueue(record(1))

    assert delivery.drain(5)
    assert delivery._worker is not parent_worker
    assert len(server.delivered) == 2
    delivery.stop()


def test_without_on_drop_a_drop_is_logged(tmp_path, caplog):
    server = Server(status=500)
    delivery = make_delivery(tmp_path, server, max_attempts=1)
    delivery.logger.propagate = True

    with caplog.at_level("WARNING", logger=delivery.logger.name):
        delivery.enqueue(record(0))
        assert delivery.drain(5)

    assert "reason=delivery_failed" in caplog.text
    delivery.stop()


@pytest.mark.parametrize("size", [0, 1001])
def test_max_batch_size_must_fit_the_server_limit(tmp_path, size):
    with pytest.raises(ValueError):
        make_delivery(tmp_path, Server(), max_batch_size=size)


def test_tracker_builds_background_delivery_from_its_type(tmp_path, monkeypatch):
    monkeypatch.setenv("AICM_QUEUE_MAXSIZE", "7")
    tracker = Tracker(
        aicm_api_key="sk-test",
        ini_path=str(tmp_path / "aicm.ini"),
        delivery_type="background",
    )
    tracker.close()

    assert isinstance(tracker.delivery, BackgroundDelivery)
    assert tracker.delivery.maxsize == 7


def test_tracker_track_returns_queue_length(tmp_path):
    server = Server()
    delivery = make_delivery(tmp_path, server)
    tracker = Tracker(
        aicm_api_key="sk-test",
        ini_path=str(tmp_path / "aicm.ini"),
        delivery=delivery,
    )

    result = tracker.track("openai::gpt-4o", {"input_tokens": 1}, response_id="x")
    tracker.close()

    assert set(result) == {"queued", "response_id"}
    assert server.delivered[0]["response_id"] == "x"
