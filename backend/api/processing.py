"""Bound CPU-heavy mesh generation across all API entry points in this worker."""
from functools import partial
from anyio import CapacityLimiter, to_thread

_GENERATION_LIMIT = CapacityLimiter(2)


async def run_generation(function, *args, **kwargs):
    return await to_thread.run_sync(partial(function, *args, **kwargs), limiter=_GENERATION_LIMIT)
