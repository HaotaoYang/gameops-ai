from pgvector import Vector

from llama_index.core.schema import (
    NodeWithScore,
    MetadataMode,
)

from llama_48e import (
    ROOT,
    build_section_chunks,
    load_documents,
    make_node,
    compare,
)


# ==========================================
# 构建测试节点
# ==========================================

def node():

    c = build_section_chunks(

        load_documents(
            ROOT / "data/knowledge"
        )

    )[0]

    return make_node(
        c,
        Vector([1.0] * 1024),
    )


# ==========================================
# 测试1：正文与向量维度
# ==========================================

def test_text():

    x = node()

    assert x.get_content(

        metadata_mode=MetadataMode.EMBED

    ) == x.text

    assert len(x.embedding) == 1024


# ==========================================
# 测试2：允许浮点数误差
# ==========================================

def test_rounding():

    h = NodeWithScore(

        node=node(),

        score=0.68,

    )

    assert compare(

        [h],

        [
            (
                h.node.node_id,
                0.680001,
            )
        ],

    )


# ==========================================
# 测试3：拒绝错误的文档ID
# ==========================================

def test_wrong_id():

    h = NodeWithScore(

        node=node(),

        score=0.68,

    )

    assert not compare(

        [h],

        [
            ("wrong", 0.68)
        ],

    )