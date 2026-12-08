import copy
import hashlib
import hmac
import json
import math
import secrets
import threading
import time

from collections import OrderedDict
from dataclasses import dataclass
from typing import Callable

from app.rag.rag_agent import RagResult


@dataclass(frozen=True)
class CacheStats:
    hits: int
    misses: int
    stores: int
    evictions: int
    expirations: int
    entries: int


@dataclass(frozen=True)
class CachedAnswer:
    result: RagResult

    cache_hit: bool

    # These fields describe THIS request, not the
    # original request that created the cached answer.
    model_called_this_request: bool | None
    retrieved_count_this_request: int | None


@dataclass(frozen=True)
class _Entry:
    result: RagResult
    expires_at: float


class TTLAnswerCache:
    """Bounded in-memory TTL + LRU cache.

    Cache keys are HMAC digests of trusted request
    context; cache values remain in process memory.
    """

    def __init__(
        self,
        *,
        ttl_seconds: float = 60.0,
        max_entries: int = 100,
        clock: Callable[[], float] | None = None,
    ) -> None:
        if (
            isinstance(ttl_seconds, bool)
            or not isinstance(
                ttl_seconds, (int, float)
            )
            or not math.isfinite(ttl_seconds)
            or ttl_seconds <= 0
        ):
            raise ValueError(
                "ttl_seconds必须是正有限数字"
            )

        if (
            type(max_entries) is not int
            or max_entries < 1
        ):
            raise ValueError(
                "max_entries必须大于等于1"
            )

        self.ttl_seconds = float(ttl_seconds)
        self.max_entries = max_entries

        self._clock = (
            clock if clock is not None
            else time.monotonic
        )

        self._secret = secrets.token_bytes(32)

        self._items: OrderedDict[
            str, _Entry
        ] = OrderedDict()

        self._lock = threading.RLock()

        self._hits = 0
        self._misses = 0
        self._stores = 0
        self._evictions = 0
        self._expirations = 0

    def make_key(
        self,
        *,
        question: str,
        top_k: int,
        scope: str,
        knowledge_version: str,
        generation_profile: str,
    ) -> str:
        """Create a non-plaintext, scoped cache key."""

        values = {
            "question": question,
            "scope": scope,
            "knowledge_version": knowledge_version,
            "generation_profile": generation_profile,
        }

        if any(
            not isinstance(value, str)
            or not value.strip()
            for value in values.values()
        ):
            raise ValueError(
                "缓存键上下文不能为空"
            )

        if type(top_k) is not int or top_k < 1:
            raise ValueError(
                "top_k必须是正整数"
            )

        payload = {
            **values,
            "question": question.strip(),
            "top_k": top_k,
        }

        serialized = json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")

        return hmac.new(
            self._secret,
            serialized,
            hashlib.sha256,
        ).hexdigest()

    def get(
        self,
        key: str,
    ) -> RagResult | None:
        with self._lock:
            entry = self._items.get(key)

            if entry is None:
                self._misses += 1
                return None

            if self._clock() >= entry.expires_at:
                del self._items[key]

                self._misses += 1
                self._expirations += 1

                return None

            self._items.move_to_end(
                key,
                last=True,
            )

            self._hits += 1

            return copy.deepcopy(
                entry.result
            )

    def put(
        self,
        key: str,
        result: RagResult,
    ) -> None:
        with self._lock:
            # Updating an existing entry counts as
            # a new store, not an eviction.
            self._items.pop(key, None)

            if len(self._items) >= self.max_entries:
                self._items.popitem(
                    last=False
                )

                self._evictions += 1

            self._items[key] = _Entry(
                result=copy.deepcopy(result),
                expires_at=(
                    self._clock()
                    + self.ttl_seconds
                ),
            )

            self._stores += 1

    def clear(self) -> None:
        """Invalidate entries, retaining cumulative stats."""

        with self._lock:
            self._items.clear()

    def stats(self) -> CacheStats:
        with self._lock:
            return CacheStats(
                hits=self._hits,
                misses=self._misses,
                stores=self._stores,
                evictions=self._evictions,
                expirations=self._expirations,
                entries=len(self._items),
            )


class CachedRagService:
    """Optional cache wrapper around an existing RagService.

    Caller must provide a TRUSTED, already-authorized
    scope. Never accept a raw client-controlled tenant
    or user ID as proof of authorization.
    """

    def __init__(
        self,
        service,
        cache: TTLAnswerCache,
        *,
        knowledge_version: str,
        generation_profile: str,
    ) -> None:
        if not knowledge_version.strip():
            raise ValueError(
                "知识库版本不能为空"
            )

        if not generation_profile.strip():
            raise ValueError(
                "生成配置标识不能为空"
            )

        self.service = service
        self.cache = cache

        self.knowledge_version = (
            knowledge_version
        )

        self.generation_profile = (
            generation_profile
        )

    def ask(
        self,
        question: str,
        *,
        top_k: int = 3,
        scope: str,
        cacheable: bool = False,
    ) -> CachedAnswer:

        if not question.strip():
            raise ValueError(
                "问题不能为空"
            )

        # Validate the trusted context even for
        # non-cacheable requests.
        key = self.cache.make_key(
            question=question,
            top_k=top_k,
            scope=scope,
            knowledge_version=(
                self.knowledge_version
            ),
            generation_profile=(
                self.generation_profile
            ),
        )

        # Privacy-first default:
        # caller must explicitly opt in to caching.
        if cacheable:
            cached = self.cache.get(key)

            if cached is not None:
                return CachedAnswer(
                    result=cached,
                    cache_hit=True,
                    model_called_this_request=False,
                    retrieved_count_this_request=0,
                )

        result = self.service.ask(
            question.strip(),
            top_k=top_k,
        )

        # Only cache a successful, cited result.
        # Never cache failed, rejected or insufficient
        # evidence results by default.
        if (
            cacheable
            and result.status == "answered"
            and result.sources
            and result.model_called is True
            and not result.issues
        ):
            self.cache.put(
                key,
                result,
            )

        return CachedAnswer(
            result=result,
            cache_hit=False,
            model_called_this_request=(
                result.model_called
            ),
            retrieved_count_this_request=(
                result.retrieved_count
            ),
        )