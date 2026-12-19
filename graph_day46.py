import argparse
import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

from app.llm import ask_model
from app.workflow_day46 import build_graph


QUESTION = (
    "昨天日活用户 1200 人，"
    "今天 900 人。"
    "下降了百分之几？"
    "能确定是新版本导致的吗？"
)


def main():

    # ======================================
    # 1. 解析命令行参数
    # ======================================

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--live",
        action="store_true",
        help="发送一次真实请求，可能产生费用",
    )

    args = parser.parse_args()

    if not args.live:
        parser.error(
            "未发送请求。确认使用本地模型后加 --live"
        )

    # ======================================
    # 2. 加载环境变量
    # ======================================

    load_dotenv(
        Path(__file__).with_name(".env"),
        override=False,
    )

    required_keys = (
        "OPENAI_MODEL",
        "OPENAI_API_KEY",
    )

    if not all(
        os.getenv(key, "").strip()
        for key in required_keys
    ):
        raise SystemExit(
            "请在本地显式设置 "
            "OPENAI_MODEL 和 OPENAI_API_KEY"
        )

    print("=== Day46 LangGraph 实战 ===")
    print("运行模式：真实模型")
    print("请求模型：", os.environ["OPENAI_MODEL"])
    print("用户问题：", QUESTION)
    print()

    # ======================================
    # 3. 创建真实模型客户端
    # ======================================

    with OpenAI(
        timeout=30,
        max_retries=0,
    ) as client:

        # 复用之前项目中的 ask_model
        graph = build_graph(
            lambda prompt: ask_model(
                prompt,
                client=client,
            )
        )

        # ==================================
        # 4. 执行工作流
        # ==================================

        initial_state = {
            "question": QUESTION
        }

        for event in graph.stream(
            initial_state,
            stream_mode="updates",
        ):

            for node, update in event.items():

                print(f"执行节点：{node}")

                print(
                    "更新字段：",
                    list(update),
                )

                if "elapsed_ms" in update:

                    print(
                        "模型耗时：",
                        update["elapsed_ms"],
                        "ms",
                    )

                if "answer" in update:

                    print()
                    print("=== 最终回答 ===")
                    print(update["answer"])

                print()

        result = graph.invoke(initial_state)

        print("=== 直接获取最终结果 ===")
        print(result["answer"])

    print("=== 工作流执行完成 ===")


if __name__ == "__main__":
    main()