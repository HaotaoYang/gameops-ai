from collections.abc import Callable
from time import perf_counter
from typing import NotRequired, TypedDict

from langgraph.graph import START, END, StateGraph


# ==========================================
# 1. 定义工作流状态
# ==========================================

class OpsState(TypedDict):
    # 用户原始问题
    question: str

    # 处理后的提示词
    prompt: NotRequired[str]

    # 模型原始回答
    raw_answer: NotRequired[str]

    # 模型调用耗时，单位毫秒
    elapsed_ms: NotRequired[int]

    # 最终回答
    answer: NotRequired[str]


# ==========================================
# 2. 第一个节点：准备输入
# ==========================================

def prepare(state: OpsState):

    question = state["question"].strip()

    if not question:
        raise ValueError("问题不能为空")

    prompt = (
        "仅依据以下模拟数据，"
        "写出计算过程，并说明不能推断什么。\n"
        f"{question}"
    )

    return {
        "prompt": prompt
    }


# ==========================================
# 3. 第三个节点：处理最终结果
# ==========================================

def finish(state: OpsState):

    answer = state["raw_answer"].strip()

    if not answer:
        raise ValueError("模型返回空文本")

    return {
        "answer": answer
    }


# ==========================================
# 4. 构建完整工作流
# ==========================================

def build_graph(
    ask: Callable[[str], str]
):

    # 第二个节点：调用模型
    def call_model(state: OpsState):

        start = perf_counter()

        reply = ask(state["prompt"])

        elapsed_ms = round(
            (perf_counter() - start) * 1000
        )

        return {
            "raw_answer": reply,
            "elapsed_ms": elapsed_ms,
        }

    # 创建工作流
    graph = StateGraph(OpsState)

    # 注册三个节点
    graph.add_node(
        "prepare",
        prepare,
    )

    graph.add_node(
        "call_model",
        call_model,
    )

    graph.add_node(
        "finish",
        finish,
    )

    # 定义执行顺序
    graph.add_edge(START, "prepare")

    graph.add_edge("prepare", "call_model")

    graph.add_edge("call_model", "finish")

    graph.add_edge("finish", END)

    # 编译成可执行工作流
    return graph.compile()