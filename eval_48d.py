import json
import os

from functools import partial
from math import ceil
from pathlib import Path
from statistics import mean
from time import perf_counter

import psycopg

from dotenv import load_dotenv
from pgvector.psycopg import register_vector


ROOT = Path(__file__).resolve().parent

load_dotenv(ROOT / ".env")


from pg_48b import MODEL, search

from app.rag.documents import (
    load_documents,
)

from app.rag.section_chunker import (
    build_section_chunks,
)

from app.rag.hybrid_search import (
    HybridSearch,
)

from app.rag.hybrid_retriever import (
    fuse_rrf,
)

from app.rag.ollama_embeddings import (
    embed,
)


# ==========================================
# 1. 开发集
# ==========================================

DEV = [

    (
        x["question"],
        x["expected_headings"],
    )

    for x in json.loads(
        (
            ROOT / "data/evaluation/rag_cases.json"
        ).read_text("utf8")
    )

] + [

    (
        "游戏号想不起来了，怎么找回？",
        ["账号找回"],
    ),

    (
        "游戏内如何提交工单？",
        ["联系客服"],
    ),

    (
        "公会改名要多少钱？",
        [],
    ),

    (
        "装备强化失败会掉级吗？",
        [],
    ),

]


# ==========================================
# 2. 独立测试集
# ==========================================

TEST = [

    (
        "周末挑战打完能拿什么奖励？",
        ["周末挑战活动"],
    ),

    (
        "刚注册的角色几级就不能参加新手成长活动了？",
        ["新手成长活动"],
    ),

    (
        "号丢了，申请恢复时要证明是本人吗？",
        ["账号找回"],
    ),

    (
        "给客服报故障需要写清哪些信息？",
        ["联系客服"],
    ),

    (
        "在哪儿能看最近谁登录过我的号？",
        ["异常登录"],
    ),

    (
        "能把游戏密码告诉队友吗？",
        ["密码保护"],
    ),

    (
        "两种活动各自的等级门槛是什么？",
        ["周末挑战活动", "新手成长活动"],
    ),

    (
        "发现异地登录怎么办，平时密码该怎么设置？",
        ["异常登录", "密码保护"],
    ),

    (
        "跨服竞技场几点结算？",
        [],
    ),

    (
        "充值不到账多久自动退款？",
        [],
    ),

    (
        "新手礼包兑换码在哪输入？",
        [],
    ),

    (
        "客服岗位的招聘工资是多少？",
        [],
    ),

]


# ==========================================
# 3. 生成五种检索结果
# ==========================================

def routes(r, t):

    kw = r["keyword"]

    vec = r["vector"]

    # 应用当前测试阈值
    keep = [
        h
        for h in vec
        if h.score >= t
    ]

    return {

        # 纯关键词
        "KW": kw,

        # 纯向量
        "V": vec,

        # 带过滤的向量
        "V+": keep,

        # 原始混合检索
        "H": r["raw"],

        # 带过滤的混合检索
        "H+": fuse_rrf(
            kw,
            keep,
            top_k=3,
        ),

    }


# ==========================================
# 4. 计算检索评测指标
# ==========================================

def metrics(rows):

    # 有相关文档的问题
    pos = [
        (gold, got[:3])
        for gold, got in rows
        if gold
    ]

    # 没有相关文档的问题
    neg = [
        got
        for gold, got in rows
        if not gold
    ]

    hit = []

    recall = []

    precision = []

    rr = []

    for gold, got in pos:

        # 正确命中的资料数量
        n = len(
            set(gold) & set(got)
        )

        # Hit@1
        hit.append(
            bool(
                got
                and got[0] in gold
            )
        )

        # Recall@3
        recall.append(
            n / len(set(gold))
        )

        # Precision@3
        precision.append(
            n / 3
        )

        # Reciprocal Rank
        rr.append(
            next(
                (
                    1 / i
                    for i, h in enumerate(
                        got,
                        1,
                    )
                    if h in gold
                ),
                0,
            )
        )

    # 无关问题误召回情况
    false_positive = [
        bool(x)
        for x in neg
    ]

    return tuple(
        map(
            mean,
            [
                hit,
                recall,
                precision,
                rr,
                false_positive,
            ],
        )
    )


# ==========================================
# 5. 汇总五种方案的效果
# ==========================================

def report(data, t):

    table = {}

    for q, gold, r in data:

        for name, hits in routes(
            r,
            t,
        ).items():

            table.setdefault(
                name,
                [],
            ).append(
                (
                    gold,
                    [
                        h.chunk.heading
                        for h in hits
                    ],
                )
            )

    return {

        name: metrics(rows)

        for name, rows in table.items()

    }


# ==========================================
# 6. 执行完整评测
# ==========================================

def run():

    chunks = build_section_chunks(
        load_documents(
            ROOT / "data/knowledge"
        )
    )

    # 确认标注和实际章节名称匹配
    labels = {
        c.heading
        for c in chunks
    }

    if (
        len(labels) != len(chunks)
        or any(
            set(g) - labels
            for _, g in DEV + TEST
        )
    ):

        raise ValueError(
            "章节名重复或标注不存在"
        )

    with psycopg.connect(
        os.environ["GAMEOPS_PG_DSN"]
    ) as db:

        db.execute(
            """
            SET TRANSACTION
            ISOLATION LEVEL REPEATABLE READ,
            READ ONLY
            """
        )

        register_vector(db)

        saved = dict(
            db.execute(
                """
                SELECT id,body
                FROM kb48
                WHERE model=%s
                """,
                (MODEL,),
            )
        )

        if saved != {
            c.id: c.content
            for c in chunks
        }:

            raise RuntimeError(
                "请先检查知识库并同步"
            )

        engine = HybridSearch(
            chunks,
            partial(search, db),
        )

        times = []

        # ==================================
        # 7. 收集真实检索结果
        # ==================================

        def collect(cases):

            result = []

            for q, gold in cases:

                start = perf_counter()

                # 真实调用本地BGE-M3
                vector = embed(
                    [q],
                    MODEL,
                )[0]

                # 真实调用PostgreSQL
                r = engine.search(
                    q,
                    vector,
                )

                elapsed = (
                    perf_counter() - start
                ) * 1000

                times.append(elapsed)

                result.append(
                    (
                        q,
                        gold,
                        r,
                    )
                )

            return result

        # ==================================
        # 8. 使用开发集选择阈值
        # ==================================

        dev = collect(DEV)

        scores = {}

        for t in (
            0.3,
            0.4,
            0.5,
            0.6,
            0.7,
        ):

            m = report(dev, t)

            scores[t] = mean(

                (
                    m[k][1]
                    + 1
                    - m[k][4]
                ) / 2

                for k in ("V+", "H+")

            )

            print(
                "开发集",
                t,
                "共同得分",
                round(scores[t], 4),
            )

        # 选择开发集表现最好的共同阈值
        t = max(
            scores,
            key=scores.get,
        )

        print(
            "锁定共同阈值",
            t,
        )

        # ==================================
        # 9. 执行独立测试集
        # ==================================

        test = collect(TEST)

    # ======================================
    # 10. 打印最终评测结果
    # ======================================

    print(
        "方案 Hit@1 Recall@3 P@3 MRR@3 误召回率"
    )

    for name, row in report(
        test,
        t,
    ).items():

        print(
            name,
            *(
                f"{x:.1%}"
                for x in row
            ),
        )

    # ======================================
    # 11. 展示每一个问题的对比
    # ======================================

    for q, gold, r in test:

        a = routes(r, t)

        print(
            q,
            "标注",
            gold,
            "V+",
            [
                h.chunk.heading
                for h in a["V+"]
            ],
            "H+",
            [
                h.chunk.heading
                for h in a["H+"]
            ],
        )

    # ======================================
    # 12. 计算整体检索P95
    # ======================================

    p95 = sorted(times)[
        ceil(0.95 * len(times)) - 1
    ]

    print(
        "完整检索实验 P95(ms)",
        round(p95, 1),
    )


if __name__ == "__main__":
    run()