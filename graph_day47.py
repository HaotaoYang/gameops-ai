import os
import sys

from time import perf_counter

from dotenv import load_dotenv
from openai import OpenAI

from app.workflow_day47 import build_graph


if __name__ == "__main__":

    # 防止误触发真实模型调用
    if sys.argv[1:] != ["--live"]:
        raise SystemExit(
            "确认调用真实模型后加 --live"
        )

    # 加载本地模型配置
    load_dotenv(".env")

    model = os.environ["OPENAI_MODEL"]

    print("请求模型", model)

    # 创建真实模型客户端
    with OpenAI(
        timeout=30,
        max_retries=0,
    ) as client:

        graph = build_graph(
            client,
            model,
        )

        # 两个独立请求
        for q in [
            "3服超过50级的玩家有多少人？",
            "50级及以上的玩家有多少人？",
        ]:

            print("\n问题", q)

            start = perf_counter()

            # 观察工作流执行过程
            for event in graph.stream(
                {"question": q},
                stream_mode="updates",
            ):

                for node, delta in event.items():

                    print("节点", node)

                    if delta.get("call"):

                        print(
                            "参数",
                            delta["call"]["arguments"],
                        )

                    if "stats" in delta:

                        print(
                            "统计",
                            delta["stats"],
                        )

                    if "answer" in delta:

                        print(
                            "回答",
                            delta["answer"],
                        )

            elapsed_ms = round(
                (perf_counter() - start) * 1000
            )

            print(
                "总耗时(ms)",
                elapsed_ms,
            )