from pathlib import Path
from unittest.mock import Mock

import pytest

from app.rag.documents import (
    load_documents,
)

from app.rag.section_chunker import (
    build_section_chunks,
)

from app.rag.hybrid_search import (
    HybridSearch,
)

from embedding_48a import CASES


# ==========================================
# 构建测试环境
# ==========================================

def sample(n, score):

    root = Path(__file__).resolve().parents[1]

    chunks = build_section_chunks(
        load_documents(
            root / "data/knowledge"
        )
    )

    c = next(
        c
        for c in chunks
        if c.heading == (
            CASES[n][1] or "联系客服"
        )
    )

    # 模拟数据库返回的候选向量分数
    lookup = Mock(
        return_value=[
            (c.id, score)
        ]
    )

    result = HybridSearch(
        chunks,
        lookup,
    ).search(
        CASES[n][0],
        [1.0],
    )

    lookup.assert_called_once()

    return result


# ==========================================
# 测试1：两路检索同时命中
# ==========================================

def test_both():

    hits = sample(
        0,
        0.7644,
    )["filtered"]

    assert len(hits) == 1

    assert hits[0].score == pytest.approx(
        2 / 61
    )


# ==========================================
# 测试2：向量检索弥补关键词遗漏
# ==========================================

def test_vector_only():

    r = sample(
        1,
        0.6835,
    )

    assert not r["keyword"]

    assert (
        r["filtered"][0].chunk.heading
        == "账号找回"
    )


# ==========================================
# 测试3：过滤无关向量结果
# ==========================================

def test_noise():

    r = sample(
        3,
        0.277,
    )

    assert r["raw"]

    assert not r["filtered"]


# ==========================================
# 测试4：阈值边界
# ==========================================

def test_boundary():

    assert sample(
        1,
        0.5,
    )["filtered"]


# ==========================================
# 测试5：保留关键词命中结果
# ==========================================

def test_keep_keyword():

    h = sample(
        0,
        0.4,
    )["filtered"][0]

    assert h.keyword_rank == 1

    assert h.vector_rank is None