import io
import json

from unittest.mock import patch

import pytest

from app.rag.ollama_embeddings import embed


# ==========================================
# 测试1至3：非法向量响应
# ==========================================

@pytest.mark.parametrize(
    "rows",
    [
        # 向量数量不一致
        [[1, 0]],

        # 向量维度不一致
        [[1, 0], [1]],

        # 存在零向量
        [[1, 0], [0, 0]],
    ],
)
def test_invalid(rows):

    data = json.dumps({
        "embeddings": rows
    }).encode()

    with patch(
        "app.rag.ollama_embeddings.urlopen",
        return_value=io.BytesIO(data),
    ):

        with pytest.raises(ValueError):

            embed(
                ["甲", "乙"],
                "bge-m3",
            )


# ==========================================
# 测试4：禁止空文本
# ==========================================

def test_blank():

    with pytest.raises(ValueError):

        embed(
            [" "],
            "bge-m3",
        )