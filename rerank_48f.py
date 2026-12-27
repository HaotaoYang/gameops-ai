import os

from functools import partial
from statistics import median
from time import perf_counter

import psycopg
from pgvector.psycopg import register_vector

from eval_48d import (
    DEV,
    TEST,
    MODEL,
    ROOT,
    HybridSearch,
    build_section_chunks,
    load_documents,
    embed,
    search,
    fuse_rrf,
    metrics,
)


def rank(names, scores):
    """按照重排序模型的相关性分数降序排列。"""

    pairs = list(
        zip(names, map(float, scores), strict=True)
    )

    if any(not 0 <= s <= 1 for _, s in pairs):
        raise ValueError("非法重排分数")

    return sorted(
        pairs,
        key=lambda x: -x[1],
    )


def pick(pairs, t):
    """过滤低相关性文档，最多保留三个。"""

    return [
        name
        for name, score in pairs
        if score >= t
    ][:3]


def quality(rows):
    """复用原有指标，并统计正例中多召回的章节数量。"""

    extra = sum(
        len(set(got) - set(gold))
        for gold, got in rows
        if gold
    )

    return (*metrics(rows), extra)


def objective(rows):
    """开发集阈值选择目标。"""

    hit, recall, _, _, fpr, extra = quality(rows)

    return (
        recall + 1 - fpr,
        -extra,
        hit,
    )


def collect(engine, model, cases):
    """真实执行混合检索与重排序。"""

    from torch.nn import Sigmoid

    data = []

    for q, gold in cases:

        # 第一阶段：原有混合检索
        start = perf_counter()

        vector = embed([q], MODEL)[0]

        r = engine.search(
            q,
            vector,
            floor=0.6,
        )

        # Day48-D 的 H+ 基线
        base = [
            h.chunk.heading
            for h in r["filtered"]
        ]

        mid = perf_counter()

        # 第二阶段：融合未经过阈值过滤的候选文档
        hits = fuse_rrf(
            r["keyword"],
            r["vector"],
            top_k=6,
        )

        names = [
            h.chunk.heading
            for h in hits
        ]

        # 将问题和候选文档组成输入对
        inputs = [
            (
                q,
                f"{h.chunk.heading}\n{h.chunk.content}",
            )
            for h in hits
        ]

        # 真实调用本地 Reranker
        scores = model.predict(
            inputs,
            batch_size=6,
            show_progress_bar=False,
            activation_fn=Sigmoid(),
        ) if inputs else []

        pairs = rank(names, scores)

        end = perf_counter()

        data.append(
            (
                gold,
                base,
                pairs,
                (mid - start) * 1000,
                (end - mid) * 1000,
            )
        )

    return data


def run():

    import torch
    from sentence_transformers import CrossEncoder

    # 自动选择推理设备
    device = os.getenv("RERANK_DEVICE") or (
        "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )

    print("设备", device)

    # 模型只加载一次
    model = CrossEncoder(
        "BAAI/bge-reranker-v2-m3",
        device=device,
    )

    chunks = build_section_chunks(
        load_documents(ROOT / "data/knowledge")
    )

    with psycopg.connect(
        os.environ["GAMEOPS_PG_DSN"]
    ) as db:

        db.execute(
            "SET TRANSACTION ISOLATION LEVEL "
            "REPEATABLE READ, READ ONLY"
        )

        register_vector(db)

        saved = dict(
            db.execute(
                "SELECT id,body FROM kb48 WHERE model=%s",
                (MODEL,),
            )
        )

        # 防止知识库内容与向量数据库不一致
        if saved != {
            c.id: c.content
            for c in chunks
        }:
            raise RuntimeError(
                "知识库与 kb48 不一致"
            )

        engine = HybridSearch(
            chunks,
            partial(search, db),
        )

        # 开发集真实执行一次
        dev = collect(engine, model, DEV)

        grid = (
            0.01,
            0.05,
            0.1,
            0.2,
            0.4,
            0.6,
            0.8,
            0.95,
        )

        # 在开发集选择阈值
        t = max(
            grid,
            key=lambda x: objective(
                [
                    (g, pick(p, x))
                    for g, _, p, *_ in dev
                ]
            ),
        )

        print("锁定重排阈值", t)

        # 阈值确定之后再执行测试集
        test = collect(engine, model, TEST)

    rows = {
        "H+": [],
        "R": [],
        "R+": [],
    }

    for i, (gold, base, pairs, _, _) in enumerate(
        test,
        1,
    ):

        got = pick(pairs, t)

        rows["H+"].append((gold, base))

        rows["R"].append(
            (gold, pick(pairs, 0))
        )

        rows["R+"].append((gold, got))

        print(
            f"T{i:02}",
            "H+", base,
            "R+", got,
        )

        # 重点分析之前出现问题的两个案例
        if i in (4, 8):
            print(
                "重排明细",
                [
                    (name, round(score, 6))
                    for name, score in pairs
                ],
            )

    print(
        "方案 Hit@1 Recall@3 P@3 "
        "MRR@3 误召回率 正例多召章节数"
    )

    for name, results in rows.items():

        *m, extra = quality(results)

        print(
            name,
            *(f"{x:.2%}" for x in m),
            extra,
        )

    # 延迟统计
    for label, values in [
        (
            "基础",
            [a for *_, a, b in test],
        ),
        (
            "新增",
            [b for *_, a, b in test],
        ),
        (
            "合计",
            [a + b for *_, a, b in test],
        ),
    ]:
        print(
            label,
            "中位数/最大值(ms)",
            round(median(values), 1),
            round(max(values), 1),
        )


if __name__ == "__main__":
    run()