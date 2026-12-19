import os

from pathlib import Path
from time import perf_counter

from app.rag.documents import (
    load_documents,
)

from app.rag.section_chunker import (
    build_section_chunks,
)

from app.rag.weighted_retriever import (
    WeightedRetriever,
)

from app.rag.vector_retriever import (
    VectorRetriever,
)

from app.rag.ollama_embeddings import (
    embed,
)


# ==========================================
# 固定评测问题与预期命中的章节
# ==========================================

CASES = [

    (
        "周末挑战活动的报名时间是什么？",
        "周末挑战活动",
    ),

    (
        "我忘了自己的游戏号，怎么才能重新拿回来？",
        "账号找回",
    ),

    (
        "刚入坑的小白能参加什么福利任务？",
        "新手成长活动",
    ),

    (
        "火星基地的具体坐标是多少？",
        None,
    ),

]


def main():

    # ======================================
    # 1. 获取模型配置
    # ======================================

    model = os.getenv(
        "OLLAMA_EMBED_MODEL",
        "bge-m3",
    )

    # ======================================
    # 2. 加载知识库
    # ======================================

    root = Path(__file__).resolve().parent

    documents = load_documents(
        root / "data/knowledge"
    )

    chunks = build_section_chunks(
        documents
    )

    if not chunks:
        raise ValueError("知识库为空")

    # ======================================
    # 3. 将所有文档片段转换成真实向量
    # ======================================

    start = perf_counter()

    texts = [
        c.content
        for c in chunks
    ]

    vectors = embed(
        texts,
        model,
    )

    # ======================================
    # 4. 构建向量检索器
    # ======================================

    index = VectorRetriever(
        chunks,
        vectors,
    )

    # ======================================
    # 5. 构建原有关键词检索器
    # ======================================

    keyword = WeightedRetriever(
        chunks
    )

    print(
        model,
        "片段数",
        len(chunks),
        "维度",
        index.dimensions,
    )

    print(
        "首条前5维",
        vectors[0][:5],
    )

    print(
        "建库毫秒",
        round(
            (perf_counter() - start) * 1000
        ),
    )

    # ======================================
    # 6. 批量将用户问题转换成向量
    # ======================================

    start = perf_counter()

    queries = embed(
        [q for q, _ in CASES],
        model,
    )

    print(
        "问题批量编码毫秒",
        round(
            (perf_counter() - start) * 1000
        ),
    )

    # ======================================
    # 7. 对比两种检索方式
    # ======================================

    for (q, target), v in zip(
        CASES,
        queries,
        strict=True,
    ):

        print(
            "\n问题",
            q,
            "预期章节",
            target,
        )

        for name, hits in [

            (
                "关键词",
                keyword.search(
                    q,
                    top_k=3,
                ),
            ),

            (
                "向量",
                index.search(
                    v,
                    top_k=3,
                ),
            ),

        ]:

            print(
                name,
                [
                    (
                        h.chunk.heading,
                        round(h.score, 4),
                    )
                    for h in hits
                ],
            )

            if target:

                print(
                    "首位命中",
                    bool(
                        hits
                        and hits[0].chunk.heading == target
                    ),
                )


if __name__ == "__main__":
    main()