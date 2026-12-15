# BackgroundDelivery

`BackgroundDelivery` sends usage records to `/track` without making the caller
wait. `enqueue` (and so `Tracker.track`) puts the record on a bounded in-memory
queue and returns at once. One worker thread takes everything that has
accumulated, up to `max_batch_size` records, and sends it in a single request.
Under load the batches grow, so delivery keeps up with traffic instead of being
held to one network round trip per record as `ImmediateDelivery` is.

Use it in web apps and workers where tracking must never slow a request. Use
[`PersistentDelivery`](persistent_delivery.md) instead when records must
survive a process restart.

## Usage

```python
from aicostmanager import BackgroundDelivery, Tracker

delivery = BackgroundDelivery()          # config from AICM.INI / environment
tracker = Tracker(delivery=delivery)

tracker.track("openai::gpt-4o", {"input_tokens": 10, "output_tokens": 20})
```

Or by type: `Tracker(delivery_type="background")`, or
`AICM_DELIVERY_TYPE=BACKGROUND`.

Share one instance across the process. Each instance runs its own worker
thread, started by its first record.

## Options

| Argument | Default | Meaning |
|---|---|---|
| `maxsize` | `10000` | Records the queue holds before new ones are dropped (`AICM_QUEUE_MAXSIZE` when built by `Tracker`) |
| `max_batch_size` | `500` | Most records sent in one request; at most 1000, the server's limit |
| `max_attempts` | `3` | Tries per batch for network errors and 5xx responses |
| `on_drop` | log a warning | Called as `on_drop(payloads, reason, error)` for every lost record |

## When records are lost

Records are kept in memory only, and each one is either sent or passed to
`on_drop`, never silently discarded:

- `"queue_full"`: the queue already held `maxsize` records.
- `"delivery_failed"`: the batch failed `max_attempts` times, or the server
  rejected it with a 4xx. A 400 or 422 for a batch is retried record by record,
  so only the invalid records are lost.
- `"abandoned"`: still queued when `stop()` timed out, or enqueued after `stop()`.

`on_drop` runs on the worker thread for delivery failures and on the caller's
thread for the other two. It should be quick and must not raise.

## Waiting for the queue

```python
delivery.drain(timeout=30)   # True once everything queued is sent or dropped
delivery.stop(timeout=10)    # drain, then stop the worker and close the client
delivery.stats()             # {"queued": ..., "total_sent": ..., "total_dropped": ...}
```

A load test or batch job that produces records faster than they can be sent
should call `drain()` from time to time rather than let the queue fill.

`Tracker.close()` calls `stop()`. If several trackers share one delivery,
override `stop` or don't close the trackers, and stop the delivery yourself at
shutdown.

## Forking

A delivery created before a fork (for example in a prefork server's master)
notices the fork the first time the child enqueues a record and starts a fresh
queue, worker and HTTP client in the child. Records still queued in the parent
stay with the parent.

## Custom worker threads

Override `_make_worker(target)` to return an unstarted thread of another class,
for frameworks that need their own thread type.
