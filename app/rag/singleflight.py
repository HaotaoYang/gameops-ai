import copy
import threading

from concurrent.futures import Future
from dataclasses import dataclass

from app.rag.answer_cache import (
    CachedAnswer,
    CachedRagService,
    TTLAnswerCache,
)


@dataclass(frozen=True)
class FlightAnswer:
    """One request's outcome and coordination path."""

    answer: CachedAnswer

    # True means this request joined an unfinished
    # computation instead of executing it.
    shared_flight: bool


@dataclass(frozen=True)
class FlightStats:
    leaders: int
    shared_waits: int
    in_flight: int
    invalidations: int


class SingleFlightCachedRagService:
    """Process-local single-flight around Day40 cache.

    Guarantees:
    - Equal trusted cache keys join one active Future.
    - Different keys can calculate concurrently.
    - Failed leaders wake their waiters.
    - Invalidation creates a new logical namespace.

    Not guaranteed:
    - Cross-process request coordination
    - Cancellation of work already running
    - A strict execution deadline
    """

    def __init__(
        self,
        service,
        cache: TTLAnswerCache,
        *,
        knowledge_version: str,
        generation_profile: str,
    ) -> None:
        if (
            not isinstance(knowledge_version, str)
            or not knowledge_version.strip()
        ):
            raise ValueError(
                "knowledge_version不能为空"
            )

        if (
            not isinstance(generation_profile, str)
            or not generation_profile.strip()
        ):
            raise ValueError(
                "generation_profile不能为空"
            )

        self._service = service
        self._cache = cache

        self._knowledge_version = (
            knowledge_version
        )

        self._generation_profile = (
            generation_profile
        )

        self._revision = 0

        self._lock = threading.RLock()

        self._flights: dict[
            str,
            Future[CachedAnswer],
        ] = {}

        self._leaders = 0
        self._shared_waits = 0
        self._invalidations = 0

        self._cached_service = (
            self._build_cached_service()
        )

    def _build_cached_service(
        self,
    ) -> CachedRagService:
        return CachedRagService(
            self._service,
            self._cache,
            knowledge_version=(
                self._knowledge_version
            ),
            generation_profile=(
                f"{self._generation_profile}"
                f"|revision={self._revision}"
            ),
        )

    def ask(
        self,
        question: str,
        *,
        top_k: int = 3,
        scope: str,
        cacheable: bool = False,
    ) -> FlightAnswer:
        """Execute one request, optionally joining its peers."""

        # Validate input even if caching is disabled.
        if not isinstance(question, str):
            raise ValueError("question必须是字符串")

        if not question.strip():
            raise ValueError("question不能为空")

        # Snapshot the current version under the lock.
        # This prevents half-updated configuration reads.
        with self._lock:
            cached_service = self._cached_service

            key = self._cache.make_key(
                question=question,
                top_k=top_k,
                scope=scope,
                knowledge_version=(
                    cached_service.knowledge_version
                ),
                generation_profile=(
                    cached_service.generation_profile
                ),
            )

            if not cacheable:
                leader = None
                future = None
            else:
                future = self._flights.get(key)

                if future is None:
                    future = Future()

                    self._flights[key] = future

                    self._leaders += 1
                    leader = True
                else:
                    self._shared_waits += 1
                    leader = False

        # Deliberately do not hold self._lock during
        # the underlying retrieval/model operation.
        if not cacheable:
            return FlightAnswer(
                answer=cached_service.ask(
                    question,
                    top_k=top_k,
                    scope=scope,
                    cacheable=False,
                ),
                shared_flight=False,
            )

        if not leader:
            # A waiter does not execute retrieval or
            # call the model itself.
            shared = future.result()

            return FlightAnswer(
                answer=CachedAnswer(
                    result=copy.deepcopy(
                        shared.result
                    ),
                    cache_hit=False,
                    model_called_this_request=False,
                    retrieved_count_this_request=0,
                ),
                shared_flight=True,
            )

        try:
            outcome = cached_service.ask(
                question,
                top_k=top_k,
                scope=scope,
                cacheable=True,
            )

        except BaseException as exc:
            # Wake all waiters, including on failure.
            future.set_exception(exc)
            raise

        else:
            future.set_result(outcome)

            return FlightAnswer(
                answer=outcome,
                shared_flight=False,
            )

        finally:
            # Remove only this exact Future.
            # Never delete a newer flight accidentally.
            with self._lock:
                if self._flights.get(key) is future:
                    del self._flights[key]

    def invalidate(
        self,
        *,
        knowledge_version: str | None = None,
    ) -> None:
        """Start a new cache namespace.

        Already running requests may finish using
        their original configuration.
        """

        with self._lock:
            if knowledge_version is not None:
                if (
                    not isinstance(
                        knowledge_version, str
                    )
                    or not knowledge_version.strip()
                ):
                    raise ValueError(
                        "knowledge_version不能为空"
                    )

                self._knowledge_version = (
                    knowledge_version
                )

            self._revision += 1

            self._cached_service = (
                self._build_cached_service()
            )

            # Old inflight leaders could still finish
            # and write old-namespace entries later.
            # New requests use a different revision.
            self._cache.clear()

            self._invalidations += 1

    def stats(self) -> FlightStats:
        with self._lock:
            return FlightStats(
                leaders=self._leaders,
                shared_waits=self._shared_waits,
                in_flight=len(self._flights),
                invalidations=self._invalidations,
            )