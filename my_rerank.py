import os

from math import isclose

import psycopg

from pgvector.psycopg import register_vector

from pgvector import Vector

from llama_index.core import (
    VectorStoreIndex,
)

from llama_index.core.schema import (
    TextNode,
    QueryBundle,
)

from llama_index.embeddings.ollama import (
    OllamaEmbedding,
)

from llama_index.vector_stores.postgres import (
    PGVectorStore,
)

from sentence_transformers import CrossEncoder

from eval_48d import (
    TEST,
    MODEL,
    ROOT,
    metrics,
)

from app.rag.documents import (
    load_documents,
)

from app.rag.section_chunker import (
    build_section_chunks,
)

# ==========================================
# 1. 从kb48表中检索相似度最高的3条数据
# ==========================================

def search(db, v):

    return db.execute(
        """
        SELECT
            id,
            1 - (embedding <=> %s) AS score,
            body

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
# 1. 将原有Chunk转换成LlamaIndex Node
# ==========================================

def make_node(c, vector):

    return TextNode(

        id_=c.id,

        text=c.content,

        # 使用上次你修复的接口
        embedding=vector.to_list(),

        metadata={

            "heading": c.heading,

            "source": c.source,

            "model": MODEL,

        },

        # 不将这些元数据拼接进Embedding正文
        excluded_embed_metadata_keys=[
            "heading",
            "source",
            "model",
        ],

    )


# ==========================================
# 2. 准备LlamaIndex实验表
# ==========================================

def prepare(db, store, chunks):

    # 从原有数据库读取文档和向量
    rows = db.execute(
        """
        SELECT
            id,
            body,
            embedding

        FROM kb48

        WHERE model = %s
        """,
        (MODEL,),
    )

    # 将查询结果转换成字典，例如：
    # saved = {
    #     "id001": ("账号找回的正文", vector1),
    #     "id002": ("密码保护的正文", vector2),
    # }
    saved = {

        i: (text, v)

        for i, text, v in rows

    }

    # 确认原有数据库与本地文档一致
    if not chunks or {

        i: x[0]

        for i, x in saved.items()

    } != {

        c.id: c.content

        for c in chunks

    }:

        raise RuntimeError(
            "先核对知识库与 kb48"
        )

    # 判断实验表是否存在
    exists = db.execute(
        """
        SELECT to_regclass(
            'public.data_gameops48e'
        )
        """
    ).fetchone()[0]

    old = []

    if exists:

        old = db.execute(
            """
            SELECT
                node_id,
                text,
                metadata_->>'model',
                metadata_->>'heading'

            FROM public.data_gameops48e
            """
        ).fetchall()

    # 第一次执行
    if not old:

        nodes = [

            make_node(
                c,
                saved[c.id][1],
            )

            for c in chunks

        ]

        store.add(nodes)

        print(
            "导入",
            len(chunks),
        )

    # 后续执行，检查现有节点
    elif sorted(old) == sorted(

        (
            c.id,
            c.content,
            MODEL,
            c.heading,
        )

        for c in chunks

    ):

        print(
            "复用",
            len(old),
        )

    else:

        raise RuntimeError(
            "实验表与当前知识库不一致，停止写入"
        )

# ==========================================
# 4. 合并并去重
# ==========================================

def merge_results(items, sql):
    results = sql.copy()
    ids = {i for i, _, _ in sql}
    for h in items:
        if h.node.node_id not in ids:
            results.append(
                (h.node.node_id, h.score, h.node.text)
            )
            ids.add(h.node.node_id)
    return sorted(results, key=lambda x: x[1], reverse=True)

# ==========================================
# 4. 真实模型与数据库实验
# ==========================================

def main():

    dsn = os.environ[
        "GAMEOPS_PG_DSN"
    ]

    if not dsn.startswith("postgresql://"):

        raise ValueError(
            "请使用 postgresql:// 格式"
        )

    # --------------------------------------
    # 创建LlamaIndex向量数据库组件
    # --------------------------------------
    # store 是 LlamaIndex 提供的向量存储对象，是 PGVectorStore 类的实例。
    store = PGVectorStore.from_params(

        connection_string=dsn.replace(
            "postgresql://",
            "postgresql+psycopg2://",
            1,
        ),

        async_connection_string=dsn.replace(
            "postgresql://",
            "postgresql+asyncpg://",
            1,
        ),

        table_name="gameops48e",

        embed_dim=1024,

    )

    # --------------------------------------
    # 创建LlamaIndex Embedding模型
    # --------------------------------------
    # model 是 LlamaIndex 提供的 Embedding 模型对象，是 OllamaEmbedding 类的实例。
    model = OllamaEmbedding(

        model_name=MODEL,

        base_url="http://127.0.0.1:11434",

    )

    # --------------------------------------
    # 读取原有知识库
    # --------------------------------------

    chunks = build_section_chunks(

        load_documents(
            ROOT / "data/knowledge"
        )

    )

    # --------------------------------------
    # 连接原有数据库
    # --------------------------------------

    with psycopg.connect(

        dsn,

        autocommit=True,

    ) as db:

        register_vector(db)

        # 初始化或复用实验表
        prepare(
            db,
            store,
            chunks,
        )

        # ----------------------------------
        # 创建LlamaIndex索引对象
        # ----------------------------------

        index = VectorStoreIndex.from_vector_store(
            store,
            embed_model=model,
        )

        # ----------------------------------
        # 获取检索器
        # ----------------------------------

        retriever = index.as_retriever(
            similarity_top_k=3,
        )

        reranker = CrossEncoder("BAAI/bge-reranker-v2-m3")

        # ----------------------------------
        # 使用Day48-D的12个测试问题
        # ----------------------------------

        for n, (q, gold) in enumerate(TEST, 1):

            # 使用LlamaIndex调用真实BGE-M3
            v = model.get_query_embedding(q)

            # 复用同一个问题向量
            bundle = QueryBundle(
                query_str=q,
                embedding=v,
            )

            # LlamaIndex框架检索 从 data_gameops48e 表中检索相似度最高的3条数据
            hits = retriever.retrieve(
                bundle
            )

            # 原有SQL检索 从 kb48 表中检索相似度最高的3条数据
            sql = search(
                db,
                v,
            )

            # print("q:", q)
            # print("gold:", gold)
            # print("sql:", sql)
            # print("hits:", hits)

            merged_results = merge_results(hits, sql)

            # print("merged_results:", merged_results)

            reranked_pairs = [(q, text) for _, _, text in merged_results]

            # print("reranked_pairs:", reranked_pairs)

            scores = reranker.predict(reranked_pairs)

            # print("scores:", scores)

            sorted_results = sorted(list(zip(merged_results, scores)), key=lambda x: x[1], reverse=True)

            results = [node_id for (node_id, _, _), score in sorted_results]

            print(f"T0{n} q: [{q}]")
            print(f"results: [{results}]")
            print(f"gold: [{gold}]")

if __name__ == "__main__":
    main()