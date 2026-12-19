import json

from typing import TypedDict

from langgraph.graph import START, END, StateGraph

from app.tools import TOOLS, execute_tool


# ==========================================
# 1. 模型行为规则
# ==========================================

RULES = (
    "你是游戏运营助手。"
    "查询玩家数量必须使用工具，禁止猜测。"
    "缺少服务器编号或等级条件就先追问，不调用工具。"
    "等级是整数，min_level 包含边界。"
    "收到结果后简短回答人数。"
)


# ==========================================
# 2. 工作流状态
# ==========================================

class State(TypedDict, total=False):

    question: str

    history: list

    call: dict | None

    stats: dict

    answer: str


# ==========================================
# 3. 构建工作流
# ==========================================

def build_graph(client, model):

    # --------------------------------------
    # 封装真实模型请求
    # --------------------------------------

    def request(items, choice):

        r = client.responses.create(
            model=model,
            instructions=RULES,
            input=items,
            tools=TOOLS,
            tool_choice=choice,
            parallel_tool_calls=False,
            store=False,
        )

        if r.status != "completed":
            raise RuntimeError(
                f"响应未完成：{r.status}"
            )

        return r

    # --------------------------------------
    # 节点1：模型决定是否调用工具
    # --------------------------------------

    def decide(s: State):

        q = s["question"].strip()

        if not q:
            raise ValueError("问题不能为空")

        items = [
            {
                "role": "user",
                "content": q,
            }
        ]

        # 第一次模型调用
        r = request(items, "auto")

        # 保存模型返回的完整输出
        out = [
            x.model_dump(exclude_none=True)
            for x in r.output
        ]

        # 提取工具调用请求
        calls = [
            x for x in out
            if x["type"] == "function_call"
        ]

        if len(calls) > 1:
            raise ValueError(
                "仅支持单次工具调用"
            )

        # 模型选择调用工具
        if calls:
            return {
                "history": items + out,
                "call": calls[0],
            }

        # 模型直接回答或追问
        return {
            "call": None,
            "answer": checked(r),
        }

    # --------------------------------------
    # 节点2：执行实际业务工具
    # --------------------------------------

    def query(s: State):

        c = s["call"]

        data = json.loads(
            execute_tool(
                c["name"],
                c["arguments"],
            )
        )

        # 只返回统计数据
        # 不将完整玩家列表发送给模型
        return {
            "stats": {
                k: data[k]
                for k in (
                    "server_id",
                    "min_level",
                    "high_level_count",
                )
            }
        }

    # --------------------------------------
    # 节点3：模型生成最终回答
    # --------------------------------------

    def reply(s: State):

        result = {
            "type": "function_call_output",
            "call_id": s["call"]["call_id"],
            "output": json.dumps(
                s["stats"]
            ),
        }

        # 第二次模型调用
        r = request(
            s["history"] + [result],
            "none",
        )

        return {
            "answer": checked(r)
        }

    # --------------------------------------
    # 注册工作流节点
    # --------------------------------------

    g = StateGraph(State)

    g.add_node("decide", decide)

    g.add_node("query", query)

    g.add_node("reply", reply)

    # --------------------------------------
    # 定义节点执行关系
    # --------------------------------------

    g.add_edge(START, "decide")

    # 今天的重点：条件边
    g.add_conditional_edges(
        "decide",
        lambda s: "query" if s["call"] else END,
    )

    g.add_edge("query", "reply")

    g.add_edge("reply", END)

    return g.compile()


# ==========================================
# 4. 检查模型文本输出
# ==========================================

def checked(r):

    text = (r.output_text or "").strip()

    if not text:
        raise ValueError("模型返回空文本")

    return text