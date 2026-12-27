import pytest

from rerank_48f import (
    rank,
    pick,
    objective,
)


def test_order():

    pairs = rank(
        ["甲", "乙", "丙", "丁"],
        [0.1, 0.8, 0.9, 0.8],
    )

    # 分数降序，分数相同时保留原来的顺序
    assert pick(pairs, 0) == [
        "丙", "乙", "丁"
    ]

    # 等于阈值时仍然保留
    assert pick(pairs, 0.8) == [
        "丙", "乙", "丁"
    ]

    # 全部低于阈值
    assert pick(pairs, 0.95) == []


def test_invalid():

    # 文档数量和分数数量不一致
    with pytest.raises(ValueError):
        rank(["甲"], [])

    # 非法模型分数
    with pytest.raises(ValueError):
        rank(["甲"], [float("nan")])


def test_extra():

    good = [
        (["甲"], ["甲"]),
        ([], []),
    ]

    noisy = [
        (["甲"], ["甲", "乙"]),
        ([], []),
    ]

    # 召回率相同，优先选择噪声更少的方案
    assert objective(good) > objective(noisy)