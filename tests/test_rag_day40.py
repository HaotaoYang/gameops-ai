import re

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from app.rag.service import RagService

from app.rag.rag_agent import (
    RagResult,
    RagSource,
)

from app.rag.answer_cache import (
    TTLAnswerCache,
    CachedRagService,
)


ROOT = Path(__file__).resolve().parents[1]

QUESTION = "50级玩家可以参加什么活动？"


class StubRagService:
    """A deterministic stand-in for RagService."""

    def __init__(
        self,
        *,
        status="answered",
        fail=False,
    ):
        self.status = status
        self.fail = fail
        self.calls = 0

    def ask(
        self,
        question,
        *,
        top_k=3,
    ):
        self.calls += 1

        if self.fail:
            raise RuntimeError(
                "secret upstream failure"
            )

        return RagResult(
            status=self.status,
            answer=f"回答：{question}。[资料1]",
            sources=(
                RagSource(
                    reference="资料1",
                    source="活动规则.md",
                    heading="周末挑战活动",
                    chunk_id="sample-chunk-1",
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
    profile="model-a-prompt-v1",
):
    if service is None:
        service = StubRagService()

    if cache is None:
        cache = TTLAnswerCache(
            ttl_seconds=60,
            max_entries=10,
        )

    return CachedRagService(
        service,
        cache,
        knowledge_version=version,
        generation_profile=profile,
    )


def query(
    wrapper,
    question=QUESTION,
    *,
    scope="public-gameops",
    top_k=3,
    cacheable=True,
):
    return wrapper.ask(
        question,
        top_k=top_k,
        scope=scope,
        cacheable=cacheable,
    )


# 1. Verify integration with real Day36 RagService.
def test_day40_real_rag_service_cache_hit():
    model = Mock()

    model.responses.create.return_value = (
        SimpleNamespace(
            output_text=(
                "50级玩家可以参加周末挑战活动。"
                "[资料1]"
            )
        )
    )

    service = RagService.from_directory(
        ROOT / "data" / "knowledge",
        client=model,
    )

    wrapper = make_wrapper(service=service)

    first = query(wrapper)
    second = query(wrapper)

    assert first.cache_hit is False
    assert second.cache_hit is True

    assert first.result.status == "answered"
    assert second.result.status == "answered"

    assert first.result.answer == (
        second.result.answer
    )

    assert (
        second.model_called_this_request
        is False
    )

    assert (
        second.retrieved_count_this_request
        == 0
    )

    model.responses.create.assert_called_once()


# 2. Question matching is exact except
# for leading and trailing whitespace.
def test_day40_question_key_isolation():
    service = StubRagService()
    wrapper = make_wrapper(service=service)

    first = query(
        wrapper,
        "账号找回",
    )

    same = query(
        wrapper,
        " 账号找回 ",
    )

    different = query(
        wrapper,
        "密码找回",
    )

    assert first.cache_hit is False
    assert same.cache_hit is True
    assert different.cache_hit is False

    assert service.calls == 2


# 3. Different trusted scopes never share
# the same cache entry.
def test_day40_scope_isolation():
    service = StubRagService()
    wrapper = make_wrapper(service=service)

    a = query(
        wrapper,
        scope="tenant-a",
    )

    b = query(
        wrapper,
        scope="tenant-b",
    )

    a_again = query(
        wrapper,
        scope="tenant-a",
    )

    assert a.cache_hit is False
    assert b.cache_hit is False
    assert a_again.cache_hit is True

    assert service.calls == 2


# 4. Different retrieval parameters
# produce independent cache entries.
def test_day40_top_k_isolation():
    service = StubRagService()
    wrapper = make_wrapper(service=service)

    first = query(
        wrapper,
        top_k=3,
    )

    second = query(
        wrapper,
        top_k=2,
    )

    third = query(
        wrapper,
        top_k=3,
    )

    assert first.cache_hit is False
    assert second.cache_hit is False
    assert third.cache_hit is True

    assert service.calls == 2


# 5. Knowledge-base versions are isolated.
def test_day40_knowledge_version_isolation():
    service = StubRagService()

    cache = TTLAnswerCache()

    v1 = make_wrapper(
        service,
        cache,
        version="kb-v1",
    )

    v2 = make_wrapper(
        service,
        cache,
        version="kb-v2",
    )

    assert query(v1).cache_hit is False
    assert query(v2).cache_hit is False
    assert query(v1).cache_hit is True

    assert service.calls == 2


# 6. Model / prompt profiles are isolated.
def test_day40_generation_profile_isolation():
    service = StubRagService()

    cache = TTLAnswerCache()

    old = make_wrapper(
        service,
        cache,
        profile="model-a-prompt-v1",
    )

    new = make_wrapper(
        service,
        cache,
        profile="model-b-prompt-v2",
    )

    assert query(old).cache_hit is False
    assert query(new).cache_hit is False
    assert query(old).cache_hit is True

    assert service.calls == 2


# 7. TTL expires at the exact boundary
# without sleeping in the test.
def test_day40_ttl_expiration():
    now = [100.0]

    cache = TTLAnswerCache(
        ttl_seconds=10,
        max_entries=10,
        clock=lambda: now[0],
    )

    service = StubRagService()

    wrapper = make_wrapper(
        service,
        cache,
    )

    assert query(wrapper).cache_hit is False

    now[0] = 109.0

    assert query(wrapper).cache_hit is True

    now[0] = 110.0

    assert query(wrapper).cache_hit is False

    assert service.calls == 2

    stats = cache.stats()

    assert stats.hits == 1
    assert stats.misses == 2
    assert stats.expirations == 1
    assert stats.entries == 1


# 8. The least recently used entry is evicted
# when capacity is exceeded.
def test_day40_lru_eviction():
    cache = TTLAnswerCache(
        ttl_seconds=60,
        max_entries=2,
    )

    service = StubRagService()

    wrapper = make_wrapper(
        service,
        cache,
    )

    query(wrapper, "问题A")
    query(wrapper, "问题B")

    # Make A the most recently used entry.
    assert query(
        wrapper,
        "问题A",
    ).cache_hit is True

    # C enters; B is the LRU entry.
    query(wrapper, "问题C")

    assert cache.stats().entries == 2
    assert cache.stats().evictions == 1

    assert query(
        wrapper,
        "问题A",
    ).cache_hit is True

    assert query(
        wrapper,
        "问题B",
    ).cache_hit is False


# 9. Failed/rejected/insufficient responses
# must not be cached by default.
def test_day40_only_successful_answers_cached():
    for status in [
        "failed",
        "rejected",
        "insufficient_evidence",
    ]:
        service = StubRagService(
            status=status
        )

        cache = TTLAnswerCache()

        wrapper = make_wrapper(
            service,
            cache,
        )

        first = query(wrapper)
        second = query(wrapper)

        assert first.cache_hit is False
        assert second.cache_hit is False

        assert service.calls == 2

        assert cache.stats().entries == 0

    failing = StubRagService(
        fail=True
    )

    cache = TTLAnswerCache()

    wrapper = make_wrapper(
        failing,
        cache,
    )

    with pytest.raises(RuntimeError):
        query(wrapper)

    assert cache.stats().entries == 0


# 10. Opt-out, validation and opaque cache keys.
def test_day40_privacy_first_cache_behavior():
    service = StubRagService()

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

    assert first.cache_hit is False
    assert second.cache_hit is False
    assert service.calls == 2

    assert cache.stats().hits == 0
    assert cache.stats().misses == 0
    assert cache.stats().entries == 0

    key = cache.make_key(
        question="我的私人问题",
        top_k=3,
        scope="trusted-user-scope",
        knowledge_version="kb-v1",
        generation_profile="model-a",
    )

    assert re.fullmatch(
        r"[0-9a-f]{64}",
        key,
    )

    assert "我的私人问题" not in key
    assert "trusted-user-scope" not in key

    with pytest.raises(ValueError):
        query(
            wrapper,
            scope=" ",
        )

    with pytest.raises(ValueError):
        query(
            wrapper,
            top_k=0,
        )

    with pytest.raises(ValueError):
        TTLAnswerCache(
            ttl_seconds=0
        )

    with pytest.raises(ValueError):
        TTLAnswerCache(
            max_entries=0
        )