"""Per-call caches of `digitize()`.

One call may read the same page several times: with and without the page network
(`page_select`), restored and original (`restore_select`), in the other orientation (the
orientation check). Those readings repeat pure computations on identical inputs. While a call is
running (`scope.active()`), functions decorated with `@scope.memo` return the stored result of an
identical earlier call; every cache is emptied when the outermost call returns, so nothing
outlives a call and no result depends on what was read before.

A memoized function must be pure: its result depends only on its arguments (compared by
content: arrays by a hash of their bytes) and on the values returned by its `flags` callable
(module switches it reads). The caller always gets its own copy of the result, so writing into
it never reaches the cache. `tests/test_scope.py` and `tests/test_golden.py` check both."""

from __future__ import annotations

import functools
import hashlib

import numpy as np

_DEPTH = [0]
_CACHES: list[dict] = []
STATS = {"hits": 0, "misses": 0}


def active() -> bool:
    return _DEPTH[0] > 0


def register(cache: dict) -> dict:
    """Register a cache dict to be emptied when the outermost call returns."""
    _CACHES.append(cache)
    return cache


def clear() -> None:
    for c in _CACHES:
        c.clear()


class call:
    """Context manager around one digitize() call (nested calls share the outermost scope)."""

    def __enter__(self):
        _DEPTH[0] += 1
        return self

    def __exit__(self, *exc):
        _DEPTH[0] -= 1
        if _DEPTH[0] == 0:
            clear()
        return False


def array_key(a) -> tuple:
    a = np.ascontiguousarray(a)
    return a.shape, str(a.dtype), hashlib.blake2b(a.data, digest_size=16).hexdigest()


class Uncacheable(TypeError):
    pass


def content_key(v, depth: int = 0):
    """A hashable key that is equal for equal content; Uncacheable for objects it cannot compare."""
    if isinstance(v, np.ndarray):
        return ("nd",) + array_key(v)
    if v is None or isinstance(v, (bool, int, float, str, bytes, np.generic)):
        return (type(v).__name__, v.item() if isinstance(v, np.generic) else v)
    if depth > 4:
        raise Uncacheable("too deep")
    if isinstance(v, (list, tuple)):
        return (type(v).__name__,) + tuple(content_key(x, depth + 1) for x in v)
    if isinstance(v, dict):
        return ("dict",) + tuple(sorted((str(k), content_key(x, depth + 1)) for k, x in v.items()))
    raise Uncacheable(type(v).__name__)


def copy_result(v):
    """Deep copy of arrays and containers (immutable scalars are shared)."""
    if isinstance(v, np.ndarray):
        return v.copy()
    if isinstance(v, list):
        return [copy_result(x) for x in v]
    if isinstance(v, tuple):
        return tuple(copy_result(x) for x in v)
    if isinstance(v, dict):
        return {k: copy_result(x) for k, x in v.items()}
    return v


def module_flags(module) -> tuple:
    """Values of a module's switches (its module-level one-element lists), for cache keys.
    `module` is a module or its name (looked up when called, so a decorator can name its own)."""
    import sys

    if isinstance(module, str):
        module = sys.modules[module]
    return tuple(
        (k, repr(v[0]))
        for k, v in sorted(vars(module).items())
        if isinstance(v, list)
        and len(v) == 1
        and not k.startswith("__")
        and (v[0] is None or isinstance(v[0], (bool, int, float, str)))
    )


def memo(flags=None):
    """Decorator: cache a pure function's results within a digitize() call (see the module doc)."""

    def deco(fn):
        cache = register({})

        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            if not active():
                return fn(*args, **kwargs)
            try:
                key = (content_key(args), content_key(kwargs), flags() if flags else None)
            except Uncacheable:
                return fn(*args, **kwargs)
            if key in cache:
                STATS["hits"] += 1
                return copy_result(cache[key])
            STATS["misses"] += 1
            out = fn(*args, **kwargs)
            cache[key] = copy_result(out)
            return out

        wrapper.cache = cache
        wrapper.uncached = fn
        return wrapper

    return deco
