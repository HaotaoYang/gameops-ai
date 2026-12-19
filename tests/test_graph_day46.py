import pytest

from app.workflow_day46 import build_graph


# ==========================================
# 测试1：状态合并与单次模型调用
# ==========================================

def test_merge_and_one_call():

    calls = []

    def fake_ask(prompt):

        calls.append(prompt)

        return " 25% "

    graph = build_graph(fake_ask)

    state = graph.invoke({
        "question": "日活"
    })

    # 确认模型只调用一次
    assert calls == [state["prompt"]]

    # 原始问题仍然保留
    assert state["question"] == "日活"

    # Prompt 中包含用户问题
    assert "日活" in calls[0]

    # 最终答案已经处理空格
    assert state["answer"] == "25%"

    # 确认耗时字段存在
    assert state["elapsed_ms"] >= 0


# ==========================================
# 测试2：空问题不能调用模型
# ==========================================

def test_empty_input():

    def fake_ask(prompt):
        pytest.fail("不应该调用模型")

    graph = build_graph(fake_ask)

    with pytest.raises(
        ValueError,
        match="问题不能为空",
    ):

        graph.invoke({
            "question": " "
        })


# ==========================================
# 测试3：模型返回空回答
# ==========================================

def test_empty_reply():

    graph = build_graph(
        lambda prompt: " "
    )

    with pytest.raises(
        ValueError,
        match="空文本",
    ):

        graph.invoke({
            "question": "问题"
        })


# ==========================================
# 测试4：异常不能偷偷降级为Mock
# ==========================================

def test_no_fallback():

    def timeout(prompt):
        raise TimeoutError

    graph = build_graph(timeout)

    with pytest.raises(TimeoutError):

        graph.invoke({
            "question": "问题"
        })


# ==========================================
# 测试5：节点执行顺序
# ==========================================

def test_order():

    graph = build_graph(str)

    events = graph.stream(
        {"question": "问题"},
        stream_mode="updates",
    )

    node_names = [
        next(iter(event))
        for event in events
    ]

    assert node_names == [
        "prepare",
        "call_model",
        "finish",
    ]


# ==========================================
# 测试6：多次请求状态隔离
# ==========================================

def test_isolation():

    graph = build_graph(str)

    graph.invoke({
        "question": "A123"
    })

    second_state = graph.invoke({
        "question": "B456"
    })

    assert "A123" not in second_state["answer"]