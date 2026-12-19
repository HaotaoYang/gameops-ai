import json
import math

from urllib.request import Request, urlopen


def embed(
    texts: list[str],
    model: str,
) -> list[list[float]]:

    # ======================================
    # 1. 校验输入
    # ======================================

    if not texts or any(
        not t.strip()
        for t in texts
    ):
        raise ValueError("输入文本不能为空")

    # ======================================
    # 2. 构造 Ollama 请求
    # ======================================

    body = {
        "model": model,
        "input": texts,
        "truncate": False,
    }

    req = Request(
        "http://127.0.0.1:11434/api/embed",
        data=json.dumps(body).encode(),
        headers={
            "Content-Type": "application/json"
        },
    )

    # ======================================
    # 3. 真实调用本地模型
    # ======================================

    with urlopen(
        req,
        timeout=120,
    ) as response:

        rows = json.load(
            response
        )["embeddings"]

    # ======================================
    # 4. 校验向量数量
    # ======================================

    if len(rows) != len(texts):

        raise ValueError(
            "返回向量数量错误"
        )

    # ======================================
    # 5. 校验向量维度和数值
    # ======================================

    dim = len(rows[0])

    for row in rows:

        if not dim or len(row) != dim:

            raise ValueError(
                "向量维度异常"
            )

        if (
            not all(
                math.isfinite(x)
                for x in row
            )
            or not any(row)
        ):

            raise ValueError(
                "向量包含非有限值或全为零"
            )

    # ======================================
    # 6. 返回真实向量
    # ======================================

    return rows