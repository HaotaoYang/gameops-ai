from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from app.rag.service import RagService

from app.rag.answer_cache import (
    TTLAnswerCache,
    CachedRagService,
)


ROOT = Path(__file__).resolve().parent

QUESTION = "50级玩家可以参加什么活动？"


def show_result(name, outcome, model):
    print(f"\n=== {name} ===")

    print("缓存命中：", outcome.cache_hit)

    print(
        "RAG状态：",
        outcome.result.status,
    )

    print(
        "当前请求调用模型：",
        outcome.model_called_this_request,
    )

    print(
        "当前请求检索数量：",
        outcome.retrieved_count_this_request,
    )

    print(
        "累计Mock模型调用：",
        model.responses.create.call_count,
    )

    print(
        "回答：",
        outcome.result.answer,
    )


def main():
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

    shared_cache = TTLAnswerCache(
        ttl_seconds=60,
        max_entries=100,
    )

    cached_v1 = CachedRagService(
        rag_service,
        shared_cache,
        knowledge_version="kb-v1",
        generation_profile=(
            "rag-prompt-v1-mock-model"
        ),
    )

    print("=== Day40 RAG答案缓存 ===")
    print("演示模式：离线Mock")
    print("真实模型API调用：无")
    print("缓存有效期：60秒")
    print("最大缓存条数：100")

    first = cached_v1.ask(
        QUESTION,
        top_k=3,
        scope="public-gameops",
        cacheable=True,
    )

    show_result(
        "第一次：缓存未命中",
        first,
        model,
    )

    second = cached_v1.ask(
        QUESTION,
        top_k=3,
        scope="public-gameops",
        cacheable=True,
    )

    show_result(
        "第二次：命中缓存",
        second,
        model,
    )

    third = cached_v1.ask(
        QUESTION,
        top_k=3,
        scope="another-authorized-scope",
        cacheable=True,
    )

    show_result(
        "第三次：不同权限范围",
        third,
        model,
    )

    fourth = cached_v1.ask(
        QUESTION,
        top_k=2,
        scope="public-gameops",
        cacheable=True,
    )

    show_result(
        "第四次：不同Top-K",
        fourth,
        model,
    )

    cached_v2 = CachedRagService(
        rag_service,
        shared_cache,
        knowledge_version="kb-v2",
        generation_profile=(
            "rag-prompt-v1-mock-model"
        ),
    )

    fifth = cached_v2.ask(
        QUESTION,
        top_k=3,
        scope="public-gameops",
        cacheable=True,
    )

    show_result(
        "第五次：知识库版本变化",
        fifth,
        model,
    )

    # Even an identical request bypasses the cache
    # when caching was not explicitly authorized.
    sixth = cached_v1.ask(
        QUESTION,
        top_k=3,
        scope="public-gameops",
        cacheable=False,
    )

    show_result(
        "第六次：明确禁用缓存",
        sixth,
        model,
    )

    stats = shared_cache.stats()

    print("\n=== 缓存统计 ===")

    print("命中：", stats.hits)
    print("未命中：", stats.misses)
    print("写入：", stats.stores)
    print("淘汰：", stats.evictions)
    print("过期：", stats.expirations)
    print("当前条目数：", stats.entries)

    print("\n=== 最终验证 ===")

    assert model.responses.create.call_count == 5

    assert stats.hits == 1
    assert stats.misses == 4
    assert stats.stores == 4
    assert stats.entries == 4

    assert second.cache_hit is True

    assert (
        second.model_called_this_request
        is False
    )

    print("缓存演示全部通过。")


if __name__ == "__main__":
    main()