import json

from unittest.mock import Mock

import pytest

from app.workflow_day47 import build_graph


# ==========================================
# 构造模型响应
# ==========================================

def run(args=None):

    client = Mock()

    call = Mock()

    call.model_dump.return_value = {
        "type": "function_call",
        "call_id": "c1",
        "name": "get_high_level_players",
        "arguments": json.dumps(args),
    }

    first = Mock(
        status="completed",
        output=[call] if args else [],
        output_text="哪个服？",
    )

    second = Mock(
        status="completed",
        output_text="查询完成",
    )

    client.responses.create.side_effect = [
        first,
        second,
    ]

    graph = build_graph(
        client,
        "test",
    )

    state = graph.invoke({
        "question": "查人数"
    })

    return state, client.responses.create


# ==========================================
# 测试1和2：等级边界
# ==========================================

@pytest.mark.parametrize(
    "level,count",
    [
        (50, 2),
        (51, 1),
    ],
)
def test_boundary(level, count):

    s, api = run({
        "server_id": 3,
        "min_level": level,
    })

    # 验证真实的工具查询结果
    assert s["stats"]["high_level_count"] == count

    # 模型应调用两次
    assert api.call_count == 2

    # 检查第二次模型输入
    result = api.call_args.kwargs["input"][-1]

    # 验证工具调用关联关系
    assert result["call_id"] == "c1"

    # 不允许传递完整玩家列表
    assert "players" not in json.loads(
        result["output"]
    )


# ==========================================
# 测试3：模型直接追问
# ==========================================

def test_clarify():

    s, api = run()

    assert api.call_count == 1

    assert s["answer"] == "哪个服？"

    assert "stats" not in s


# ==========================================
# 测试4：非法服务器编号
# ==========================================

def test_invalid():

    with pytest.raises(ValueError):

        run({
            "server_id": 0,
            "min_level": 50,
        })