import argparse
import os
import sys

from app.rag.production_checks import (
    inspect_readiness,
)


def show_report(label, report):
    print(f"\n=== {label} ===")

    print("环境：", report.environment)
    print("允许就绪：", report.ready)

    if report.issue_codes:
        print("阻断项：")

        for code in report.issue_codes:
            print(" -", code)
    else:
        print("配置检查通过")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--strict-production",
        action="store_true",
        help="按生产环境策略执行真实阻断检查",
    )

    args = parser.parse_args()

    if args.strict_production:
        settings = dict(os.environ)
        settings["GAMEOPS_ENV"] = "production"

        report = inspect_readiness(
            env=settings
        )

        show_report(
            "生产环境部署前检查",
            report,
        )

        return 0 if report.ready else 1

    development = inspect_readiness(
        env={
            **os.environ,
            "GAMEOPS_ENV": "development",
        }
    )

    show_report(
        "当前配置的开发环境检查",
        development,
    )

    production = inspect_readiness(
        env={
            **os.environ,
            "GAMEOPS_ENV": "production",
        }
    )

    show_report(
        "同一配置的生产环境策略模拟",
        production,
    )

    print(
        "\n注意：当前生产配置不具备放行条件。"
    )

    return 0 if development.ready else 1


if __name__ == "__main__":
    sys.exit(main())