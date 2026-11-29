"""Local multiprocessing with stable per-path seeds and independent item results."""

from collections import deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from hashlib import blake2b
from itertools import islice
from pathlib import Path
from typing import Iterable, Iterator

from .api import ConversionResult, convert_file
from .config import ConversionConfig


@dataclass(frozen=True)
class BatchItem:
    path: Path
    seed: int
    result: ConversionResult | None
    error: str | None


def _convert_item(job) -> BatchItem:
    path, config = job
    try:
        return BatchItem(path, config.seed, convert_file(path, config=config), None)
    except Exception as error:
        return BatchItem(path, config.seed, None, f"{type(error).__name__}: {error}")


def _job(value, config):
    path = Path(value)
    digest = blake2b(digest_size=8)
    digest.update(str(config.seed).encode("ascii") + b"\0" + str(path).encode("utf-8"))
    return path, replace(config, seed=int.from_bytes(digest.digest(), "little"))


def iter_batch(paths: Iterable[str | Path], *, config=ConversionConfig(), workers=2) -> Iterator[BatchItem]:
    """Yield outcomes in input order with bounded prefetch and stable per-path seeds."""
    if workers < 1:
        raise ValueError("workers must be positive")
    jobs = (_job(path, config) for path in paths)
    if workers == 1:
        yield from map(_convert_item, jobs)
        return

    batch = list(islice(jobs, workers * 4))
    if not batch:
        return
    with ProcessPoolExecutor(max_workers=min(workers, len(batch))) as executor:
        pending = deque(executor.submit(_convert_item, job) for job in batch)
        try:
            while pending:
                yield pending.popleft().result()
                job = next(jobs, None)
                if job is not None:
                    pending.append(executor.submit(_convert_item, job))
        finally:
            for future in pending:
                future.cancel()


def convert_batch(paths: Iterable[str | Path], *, config=ConversionConfig(), workers=2) -> list[BatchItem]:
    """Return one outcome per path in input order. Seeds depend on the supplied path spelling."""
    return list(iter_batch(paths, config=config, workers=workers))
