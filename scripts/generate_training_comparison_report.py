from pathlib import Path

from ml.reporting.comparison_report import generate_and_write_comparison_report


def main() -> None:
    project_root = Path.cwd()

    json_path, markdown_path = generate_and_write_comparison_report(project_root)

    print(f"JSON report written to: {json_path}")
    print(f"Markdown report written to: {markdown_path}")


if __name__ == "__main__":
    main()

