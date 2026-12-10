import threading
import time

from concurrent.futures import ThreadPoolExecutor

from app.rag.answer_cache import TTLAnswerCache
from app.rag.singleflight import (
    SingleFlightCachedRagService,
)
from app.rag.rag_agent import (
    RagResult,
    RagSource,
)


QUESTION = "50级玩家可以参加什么活动？"


class BlockingMockService:
    """Simulate an ongoing model request."""

    def __init__(self):
        self.started = threading.Event()
        self.release = threading.Event()

        self.lock = threading.Lock()
        self.calls = 0

    def ask(self, question, *, top_k=3):
        with self.lock:
            self.calls += 1
            call_number = self.calls

        self.started.set()

        if not self.release.wait(timeout=5):
            raise TimeoutError(
                "Mock model was not released"
            )

        return RagResult(
            status="answered",
            answer=(
                f"Mock回答{call_number}："
                "50级玩家可以参加周末挑战活动。"
                "[资料1]"
            ),
            sources=(
                RagSource(
                    reference="资料1",
                    source="活动规则.md",
                    heading="周末挑战活动",
                    chunk_id="mock-chunk-1",
                    score=10.0,
                ),
            ),
            retrieved_count=1,
            model_called=True,
            issues=(),
        )


def ask_once(service):
    return service.ask(
        QUESTION,
        top_k=3,
        scope="public-gameops",
        cacheable=True,
    )


def wait_for_waiters(service, expected, timeout=3):
    deadline = time.monotonic() + timeout

    while time.monotonic() < deadline:
        if service.stats().shared_waits >= expected:
            return True

        time.sleep(0.002)

    return False


def main():
    model = BlockingMockService()

    cache = TTLAnswerCache(
        ttl_seconds=60,
        max_entries=100,
    )

    service = SingleFlightCachedRagService(
        model,
        cache,
        knowledge_version="kb-v1",
        generation_profile="day41-mock",
    )

    print("=== Day41 Single-flight并发演示 ===")
    print("运行模式：离线Mock")
    print("真实模型API调用：0")
    print("并发请求数：6")

    started = time.perf_counter()

    with ThreadPoolExecutor(max_workers=6) as pool:
        first = pool.submit(
            ask_once,
            service,
        )

        if not model.started.wait(timeout=3):
            raise RuntimeError(
                "Leader未启动"
            )

        others = [
            pool.submit(
                ask_once,
                service,
            )
            for _ in range(5)
        ]

        try:
            if not wait_for_waiters(
                service,
                expected=5,
            ):
                raise RuntimeError(
                    "没有观察到全部5个Waiter"
                )
        finally:
            # Never leave the blocked mock waiting.
            model.release.set()

        results = [
            first.result(timeout=3),
            *[
                future.result(timeout=3)
                for future in others
            ],
        ]

    elapsed_ms = (
        time.perf_counter() - started
    ) * 1000

    print("\n=== 并发结果 ===")

    for index, outcome in enumerate(
        results,
        start=1,
    ):
        print(
            f"请求{index}: "
            f"shared_flight={outcome.shared_flight}, "
            f"cache_hit={outcome.answer.cache_hit}, "
            f"model_called_this_request="
            f"{outcome.answer.model_called_this_request}"
        )

    flight_stats = service.stats()
    cache_stats = cache.stats()

    print("\n=== Single-flight统计 ===")
    print("Leader数量：", flight_stats.leaders)
    print("Waiter数量：", flight_stats.shared_waits)
    print("进行中的Flight：", flight_stats.in_flight)

    print("\n=== 缓存统计 ===")
    print("Hit：", cache_stats.hits)
    print("Miss：", cache_stats.misses)
    print("Store：", cache_stats.stores)

    print("\n=== 最终验证 ===")

    print("Mock模型调用次数：", model.calls)
    print("总执行耗时：", round(elapsed_ms, 3), "ms")

    assert model.calls == 1
    assert flight_stats.leaders == 1
    assert flight_stats.shared_waits == 5
    assert flight_stats.in_flight == 0

    assert sum(
        result.shared_flight
        for result in results
    ) == 5

    assert cache_stats.stores == 1

    # A subsequent request uses the completed cache.
    cached = ask_once(service)

    assert cached.answer.cache_hit is True
    assert cached.shared_flight is False
    assert model.calls == 1

    print("随后再次请求：缓存命中")
    print("模型调用次数仍为：", model.calls)
    print("\nSingle-flight演示通过。")


if __name__ == "__main__":
    main()