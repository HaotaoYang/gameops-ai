import argparse
import os

from pathlib import Path

import psycopg

from dotenv import load_dotenv

from pgvector import Vector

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

from app.rag.vector_retriever import (
    VectorRetriever,
)

from embedding_48a import CASES


# ==========================================
# 1. 初始化配置
# ==========================================

ROOT = Path(__file__).resolve().parent

load_dotenv(ROOT / ".env")

MODEL = os.getenv(
    "OLLAMA_EMBED_MODEL",
    "bge-m3",
)


# ==========================================
# 2. 同步知识库
# ==========================================

def sync(db, chunks):

    # 查询之前已经存储的文档内容
    old = dict(
        db.execute(
            """
            SELECT id, body
            FROM kb48
            WHERE model = %s
            """,
            (MODEL,),
        )
    )

    # 只处理新增或者发生变化的文档
    changed = [
        c
        for c in chunks
        if old.get(c.id) != c.content
    ]

    if changed:

        # 批量生成真实向量
        rows = embed(
            [
                c.content
                for c in changed
            ],
            MODEL,
        )

        # 保存向量
        for c, v in zip(
            changed,
            rows,
            strict=True,
        ):

            db.execute(
                """
                INSERT INTO kb48 (
                    model,
                    id,
                    body,
                    embedding
                )
                VALUES (
                    %s,
                    %s,
                    %s,
                    %s
                )

                ON CONFLICT (model, id)
                DO UPDATE SET

                    body = excluded.body,

                    embedding = excluded.embedding
                """,
                (
                    MODEL,
                    c.id,
                    c.content,
                    Vector(v),
                ),
            )

    # 清理当前模型下已经不存在的知识库片段
    db.execute(
        """
        DELETE FROM kb48
        WHERE model = %s
        AND NOT (id = ANY(%s))
        """,
        (
            MODEL,
            [c.id for c in chunks],
        ),
    )

    print(
        "文档编码数",
        len(changed),
    )


# ==========================================
# 3. SQL 向量检索
# ==========================================

def search(db, v):

    return db.execute(
        """
        SELECT
            id,
            1 - (embedding <=> %s) AS score

        FROM kb48

        WHERE model = %s

        ORDER BY score DESC, id

        LIMIT 3
        """,
        (
            Vector(v),
            MODEL,
        ),
    ).fetchall()


# ==========================================
# 4. 对比数据库检索与内存检索
# ==========================================

def check(db, chunks):

    # 读取数据库中已经保存的向量
    stored = {

        i: (body, v)

        for i, body, v in db.execute(
            """
            SELECT id, body, embedding
            FROM kb48
            WHERE model = %s
            """,
            (MODEL,),
        )

    }

    # 检查数据库与当前知识库是否一致
    if {
        i: x[0]
        for i, x in stored.items()
    } != {
        c.id: c.content
        for c in chunks
    }:

        raise RuntimeError(
            "请先执行 sync"
        )

    # 使用数据库中的向量构建内存对照组
    ref = VectorRetriever(
        chunks,
        [
            stored[c.id][1].to_list()
            for c in chunks
        ],
    )

    names = {
        c.id: c.heading
        for c in chunks
    }

    # 只需要对用户问题生成向量
    queries = embed(
        [
            q
            for q, _ in CASES
        ],
        MODEL,
    )

    print(
        "复用文档向量",
        len(stored),
        "问题编码数",
        len(queries),
    )

    # 对比之前的4个问题
    for (q, _), v in zip(
        CASES,
        queries,
        strict=True,
    ):

        # PostgreSQL 向量检索
        sql = search(db, v)

        # Python 内存向量检索
        py = ref.search(
            v,
            top_k=3,
        )

        print(
            "\n问题",
            q,
        )

        print(
            "PostgreSQL结果",
            [
                (
                    names[i],
                    round(s, 4),
                )
                for i, s in sql
            ],
        )

        # 对比排名与分数
        for (i, score), hit in zip(
            sql,
            py,
            strict=True,
        ):

            if (
                i != hit.chunk.id
                or abs(score - hit.score) > 1e-5
            ):

                raise RuntimeError(
                    f"排名或分数不一致："
                    f"{i} / {hit.chunk.id}"
                )

    print("\n四组 Top-3 对照通过")


# ==========================================
# 5. 数据库初始化与执行入口
# ==========================================

def run(mode):

    chunks = build_section_chunks(
        load_documents(
            ROOT / "data/knowledge"
        )
    )

    # 防止误清理整个知识库
    if (
        not chunks
        or len({c.id for c in chunks}) != len(chunks)
    ):

        raise ValueError(
            "知识库为空或片段 ID 重复"
        )

    # 建立 PostgreSQL 连接
    with psycopg.connect(
        os.environ["GAMEOPS_PG_DSN"]
    ) as db:

        if mode == "sync":

            # 启用向量扩展
            db.execute(
                """
                CREATE EXTENSION
                IF NOT EXISTS vector
                """
            )

            # 创建向量表
            db.execute(
                """
                CREATE TABLE IF NOT EXISTS kb48 (

                    model TEXT,

                    id TEXT,

                    body TEXT NOT NULL,

                    embedding VECTOR(1024)
                        NOT NULL,

                    PRIMARY KEY (model, id)
                )
                """
            )

        # 注册 pgvector 类型
        register_vector(db)

        if mode == "sync":

            sync(db, chunks)

        else:

            check(db, chunks)


# ==========================================
# 6. 命令行参数
# ==========================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "mode",
        choices=[
            "sync",
            "check",
        ],
    )

    args = parser.parse_args()

    run(args.mode)