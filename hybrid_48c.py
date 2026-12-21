import os

from functools import partial

import psycopg

from pgvector.psycopg import (
    register_vector,
)

from app.rag.documents import (
    load_documents,
)

from app.rag.section_chunker import (
    build_section_chunks,
)

from app.rag.ollama_embeddings import (
    embed,
)

from app.rag.hybrid_search import (
    HybridSearch,
)

from embedding_48a import CASES

from pg_48b import (
    ROOT,
    MODEL,
    search,
)


def main():

    # ======================================
    # 1. 加载本地知识库
    # ======================================

    documents = load_documents(
        ROOT / "data/knowledge"
    )

    chunks = build_section_chunks(
        documents
    )

    # ======================================
    # 2. 使用真实 BGE-M3 编码问题
    # ======================================

    vectors = embed(
        [
            q
            for q, _ in CASES
        ],
        MODEL,
    )

    # ======================================
    # 3. 连接 PostgreSQL
    # ======================================

    with psycopg.connect(
        os.environ["GAMEOPS_PG_DSN"]
    ) as db:

        # 保证本次实验读取一致的数据快照
        db.execute(
            """
            SET TRANSACTION
            ISOLATION LEVEL REPEATABLE READ,
            READ ONLY
            """
        )

        register_vector(db)

        # ==================================
        # 4. 检查本地文档与数据库的一致性
        # ==================================

        saved = dict(
            db.execute(
                """
                SELECT id, body
                FROM kb48
                WHERE model = %s
                """,
                (MODEL,),
            )
        )

        if not saved or saved != {
            c.id: c.content
            for c in chunks
        }:

            raise RuntimeError(
                "请检查知识库并执行 "
                "python pg_48b.py sync"
            )

        # ==================================
        # 5. 初始化混合检索器
        # ==================================

        engine = HybridSearch(
            chunks,
            partial(search, db),
        )

        # ==================================
        # 6. 逐个问题进行检索
        # ==================================

        for (q, target), v in zip(
            CASES,
            vectors,
            strict=True,
        ):

            print(
                "\n问题",
                q,
                "预期",
                target,
            )

            results = engine.search(
                q,
                v,
                floor=0.5,
            )

            # 输出原始检索结果
            for name in (
                "keyword",
                "vector",
            ):

                print(
                    name,
                    [
                        (
                            h.chunk.heading,
                            round(h.score, 4),
                        )
                        for h in results[name]
                    ],
                )

            # 输出混合检索结果
            for name in (
                "raw",
                "filtered",
            ):

                print(
                    name,
                    [
                        (
                            h.chunk.heading,
                            round(h.score, 6),
                            h.keyword_rank,
                            h.vector_rank,
                        )
                        for h in results[name]
                    ],
                )

            # 检查最终结果是否符合预期
            hits = results["filtered"]

            ok = (
                hits[0].chunk.heading
                if hits
                else None
            ) == target

            print(
                "符合预期",
                ok,
            )


if __name__ == "__main__":
    main()