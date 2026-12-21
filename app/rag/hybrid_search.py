from app.rag.hybrid_retriever import (
    fuse_rrf,
)

from app.rag.vector_retriever import (
    VectorSearchHit,
)

from app.rag.weighted_retriever import (
    WeightedRetriever,
)


class HybridSearch:

    def __init__(self, chunks, lookup):

        # 根据 Chunk ID 快速找到对应文档
        self.by_id = {
            c.id: c
            for c in chunks
        }

        # 初始化关键词检索器
        self.keyword = WeightedRetriever(
            chunks
        )

        # 注入数据库向量检索函数
        self.lookup = lookup

    def search(
        self,
        question,
        vector,
        *,
        floor=0.5,
    ):

        # ==================================
        # 1. 参数校验
        # ==================================

        if not question.strip():
            raise ValueError(
                "问题不能为空"
            )

        if not -1 <= floor <= 1:
            raise ValueError(
                "非法余弦阈值"
            )

        # ==================================
        # 2. 关键词检索
        # ==================================

        kw = self.keyword.search(
            question,
            top_k=3,
        )

        # ==================================
        # 3. PostgreSQL 向量检索
        # ==================================

        vec = [

            VectorSearchHit(
                chunk=self.by_id[i],
                score=score,
            )

            for i, score in self.lookup(
                vector
            )

        ]

        # ==================================
        # 4. 向量相似度过滤
        # ==================================

        kept = [
            h
            for h in vec
            if h.score >= floor
        ]

        # ==================================
        # 5. RRF 混合排序
        # ==================================

        return {

            # 原始关键词结果
            "keyword": kw,

            # 原始向量结果
            "vector": vec,

            # 未进行相似度过滤的混合检索
            "raw": fuse_rrf(
                kw,
                vec,
                top_k=3,
            ),

            # 进行相似度过滤后的混合检索
            "filtered": fuse_rrf(
                kw,
                kept,
                top_k=3,
            ),

        }