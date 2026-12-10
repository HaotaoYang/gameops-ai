import threading
import time

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from app.rag.answer_cache import TTLAnswerCache
from app.rag.singleflight import (
    SingleFlightCachedRagService,
)

from app.rag.rag_agent import (
    RagResult,
    RagSource,
)

from app.rag.service import RagService


ROOT = Path(__file__).resolve().parents[1]

QUESTION = "50级玩家可以参加什么活动？"


class StubService:
    def __init__(self):
        self.lock = threading.Lock()
        self.calls = 0

    def ask(self, question, *, top_k=3):
        with self.lock:
            self.calls += 1
            number = self.calls

        return RagResult(
            status="answered",
            answer=f"回答{number}。[资料1]",
            sources=(
                RagSource(
                    reference="资料1",
                    source="活动规则.md",
                    heading="周末挑战活动",
                    chunk_id="chunk-1",
                    score=10.0,
                ),
            ),
            retrieved_count=1,
            model_called=True,
            issues=(),
        )


class BlockingService(StubService):
    def __init__(self, *, fail=False):
        super().__init__()

        self.fail = fail
        self.started = threading.Event()
        self.release = threading.Event()

    def ask(self, question, *, top_k=3):
        with self.lock:
            self.calls += 1
            number = self.calls

        self.started.set()

        if not self.release.wait(timeout=5):
            raise TimeoutError("blocked mock timed out")

        if self.fail:
            raise RuntimeError(
                "secret model failure"
            )

        return RagResult(
            status="answered",
            answer=f"回答{number}。[资料1]",
            sources=(
                RagSource(
                    reference="资料1",
                    source="活动规则.md",
                    heading="周末挑战活动",
                    chunk_id="chunk-1",
                    score=10.0,
                ),
            ),
            retrieved_count=1,
            model_called=True,
            issues=(),
        )


def make_wrapper(
    service=None,
    cache=None,
    *,
    version="kb-v1",
    profile="profile-v1",
):
    if service is None:
        service = StubService()

    if cache is None:
        cache = TTLAnswerCache(
            ttl_seconds=60,
            max_entries=100,
        )

    return SingleFlightCachedRagService(
        service,
        cache,
        knowledge_version=version,
        generation_profile=profile,
    )


def query(
    wrapper,
    *,
    question=QUESTION,
    top_k=3,
    scope="public-gameops",
    cacheable=True,
):
    return wrapper.ask(
        question,
        top_k=top_k,
        scope=scope,
        cacheable=cacheable,
    )


def wait_until_shared(
    wrapper,
    target,
    timeout=3,
):
    deadline = time.monotonic() + timeout

    while time.monotonic() < deadline:
        if wrapper.stats().shared_waits >= target:
            return True

        time.sleep(0.002)

    return False


# 1. Sequential calls use Day40 completed cache.
def test_day41_sequential_cache_hit():
    service = StubService()
    wrapper = make_wrapper(service)

    first = query(wrapper)
    second = query(wrapper)

    assert first.shared_flight is False
    assert second.shared_flight is False

    assert first.answer.cache_hit is False
    assert second.answer.cache_hit is True

    assert service.calls == 1


# 2. Six overlapping same-key requests share
# exactly one underlying calculation.
def test_day41_six_concurrent_requests():
    service = BlockingService()
    wrapper = make_wrapper(service)

    with ThreadPoolExecutor(max_workers=6) as pool:
        first = pool.submit(query, wrapper)

        try:
            assert service.started.wait(timeout=3)

            others = [
                pool.submit(query, wrapper)
                for _ in range(5)
            ]

            assert wait_until_shared(
                wrapper, 5
            )

        finally:
            service.release.set()

        outcomes = [
            first.result(timeout=3),
            *[
                task.result(timeout=3)
                for task in others
            ],
        ]

    assert service.calls == 1

    assert sum(
        item.shared_flight
        for item in outcomes
    ) == 5

    assert wrapper.stats().leaders == 1
    assert wrapper.stats().shared_waits == 5
    assert wrapper.stats().in_flight == 0

    assert all(
        item.answer.result.status == "answered"
        for item in outcomes
    )

    assert sum(
        item.answer.model_called_this_request
        is True
        for item in outcomes
    ) == 1


# 3. Different trusted scopes cannot
# share a completed answer.
def test_day41_scope_isolation():
    service = StubService()
    wrapper = make_wrapper(service)

    first = query(
        wrapper,
        scope="tenant-a",
    )

    second = query(
        wrapper,
        scope="tenant-b",
    )

    third = query(
        wrapper,
        scope="tenant-a",
    )

    assert first.answer.cache_hit is False
    assert second.answer.cache_hit is False
    assert third.answer.cache_hit is True

    assert service.calls == 2


# 4. Retrieval parameters and generation
# profiles remain isolated.
def test_day41_parameter_and_profile_isolation():
    service = StubService()
    cache = TTLAnswerCache()

    first_wrapper = make_wrapper(
        service,
        cache,
        profile="prompt-a",
    )

    second_wrapper = make_wrapper(
        service,
        cache,
        profile="prompt-b",
    )

    assert query(
        first_wrapper, top_k=3
    ).answer.cache_hit is False

    assert query(
        first_wrapper, top_k=2
    ).answer.cache_hit is False

    assert query(
        second_wrapper, top_k=3
    ).answer.cache_hit is False

    assert query(
        first_wrapper, top_k=3
    ).answer.cache_hit is True

    assert service.calls == 3


# 5. Explicitly disabled caching also bypasses
# single-flight coordination.
def test_day41_cache_bypass():
    service = StubService()
    cache = TTLAnswerCache()

    wrapper = make_wrapper(
        service,
        cache,
    )

    first = query(
        wrapper,
        cacheable=False,
    )

    second = query(
        wrapper,
        cacheable=False,
    )

    assert first.shared_flight is False
    assert second.shared_flight is False

    assert first.answer.cache_hit is False
    assert second.answer.cache_hit is False

    assert service.calls == 2

    assert wrapper.stats().leaders == 0
    assert wrapper.stats().shared_waits == 0

    assert cache.stats().entries == 0


# 6. Leader failures wake all waiting
# same-key requests without caching errors.
def test_day41_failure_propagates_to_waiters():
    service = BlockingService(
        fail=True
    )

    cache = TTLAnswerCache()

    wrapper = make_wrapper(
        service,
        cache,
    )

    with ThreadPoolExecutor(max_workers=3) as pool:
        leader = pool.submit(query, wrapper)

        try:
            assert service.started.wait(timeout=3)

            followers = [
                pool.submit(query, wrapper)
                for _ in range(2)
            ]

            assert wait_until_shared(
                wrapper, 2
            )

        finally:
            service.release.set()

        futures = [
            leader,
            *followers,
        ]

        for task in futures:
            with pytest.raises(
                RuntimeError,
                match="secret model failure",
            ):
                task.result(timeout=3)

    assert service.calls == 1
    assert wrapper.stats().in_flight == 0

    assert cache.stats().entries == 0


# 7. Once a failed flight is removed,
# a later request is allowed to retry.
def test_day41_retry_after_failed_flight():
    service = BlockingService(
        fail=True
    )

    service.release.set()

    wrapper = make_wrapper(service)

    with pytest.raises(RuntimeError):
        query(wrapper)

    assert wrapper.stats().in_flight == 0

    service.fail = False

    recovered = query(wrapper)

    assert recovered.answer.result.status == (
        "answered"
    )

    assert recovered.answer.cache_hit is False

    assert service.calls == 2


# 8. Explicit invalidation changes the
# logical cache namespace.
def test_day41_explicit_invalidation():
    service = StubService()
    cache = TTLAnswerCache()

    wrapper = make_wrapper(
        service,
        cache,
    )

    first = query(wrapper)
    cached = query(wrapper)

    assert first.answer.cache_hit is False
    assert cached.answer.cache_hit is True

    wrapper.invalidate(
        knowledge_version="kb-v2"
    )

    new_version = query(wrapper)

    assert new_version.answer.cache_hit is False
    assert service.calls == 2

    assert wrapper.stats().invalidations == 1

    assert query(
        wrapper
    ).answer.cache_hit is True


# 9. Invalidation while the old leader is
# running must not expose the old answer
# through the new namespace.
def test_day41_invalidation_during_flight():
    service = BlockingService()

    cache = TTLAnswerCache()

    wrapper = make_wrapper(
        service,
        cache,
    )

    with ThreadPoolExecutor(max_workers=2) as pool:
        old_future = pool.submit(
            query,
            wrapper,
        )

        try:
            assert service.started.wait(timeout=3)

            wrapper.invalidate(
                knowledge_version="kb-v2"
            )

        finally:
            service.release.set()

        old_result = old_future.result(timeout=3)

    new_result = query(wrapper)

    assert old_result.answer.cache_hit is False
    assert new_result.answer.cache_hit is False

    assert service.calls == 2

    assert (
        old_result.answer.result.answer
        != new_result.answer.result.answer
    )

    assert query(
        wrapper
    ).answer.cache_hit is True


# 10. Single-flight stays compatible
# with Day36 real RagService and Mock API.
def test_day41_real_rag_service_compatibility():
    model = Mock()

    model.responses.create.return_value = (
        SimpleNamespace(
            output_text=(
                "50级玩家可以参加周末挑战活动。"
                "[资料1]"
            )
        )
    )

    rag_service = RagService.from_directory(
        ROOT / "data" / "knowledge",
        client=model,
    )

    cache = TTLAnswerCache()

    wrapper = make_wrapper(
        rag_service,
        cache,
    )

    first = query(wrapper)
    second = query(wrapper)

    assert first.answer.result.status == (
        "answered"
    )

    assert second.answer.cache_hit is True

    assert first.answer.result.answer == (
        second.answer.result.answer
    )

    assert (
        second.answer.model_called_this_request
        is False
    )

    model.responses.create.assert_called_once()