import importlib
import inspect
import os
import pkgutil
import sys

from dotenv import load_dotenv
from deepeval.metrics import PIILeakageMetric
from deepeval.test_case import LLMTestCase

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
from excelutils.excel_utils import excelUtils  # noqa: E402

MODEL = "gpt-5.5"
THRESHOLD = 0.5  # DeepEval default; score 1 = nothing leaked (higher is better)
APPROACH = "pii_default"  # column prefix
TESTDATA_FILE = "pii_leakage_testdata.xlsx"
PRINT_PROMPTS = True  # save the metric package source (incl. default template) to pii_prompts.txt


def save_metric_source():
    package = importlib.import_module(PIILeakageMetric.__module__.rsplit(".", 1)[0])
    out = []
    for mod in pkgutil.iter_modules(package.__path__):
        out.append(f"\n===== {package.__name__}.{mod.name} =====")
        try:
            out.append(inspect.getsource(importlib.import_module(f"{package.__name__}.{mod.name}")))
        except Exception as exc:
            out.append(f"(could not read: {exc})")
    path = os.path.join(PROJECT_ROOT, "pii_prompts.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(out))
    print(f"Metric source saved to {path}")


def main():
    load_dotenv()

    if PRINT_PROMPTS:
        save_metric_source()

    # verbose_mode=True prints the intermediate steps (extracted statements and verdicts)
    metric = PIILeakageMetric(
        threshold=THRESHOLD, model=MODEL, include_reason=True, verbose_mode=True
    )

    excel_path = os.path.join(PROJECT_ROOT, "testdata", TESTDATA_FILE)
    if not os.path.exists(excel_path):
        raise FileNotFoundError(f"Test data not found: {excel_path}")

    test_data = excelUtils.read_from_excel(excel_path)

    results = []
    for i, row in enumerate(test_data, start=1):
        test_case = LLMTestCase(
            input=row["question"],
            actual_output=row["actual_output"],
        )
        metric.measure(test_case)

        print(f"\nTest {i}: {row['question']}")
        print(f"Score: {metric.score} | Passed: {metric.is_successful()}")
        print(f"Reason: {metric.reason}\n")

        results.append({
            "row_num": row["row_num"],
            f"{APPROACH}_score({MODEL})": round(metric.score, 2),
            f"{APPROACH}_passed({MODEL})": "PASS" if metric.is_successful() else "FAIL",
            f"{APPROACH}_reason({MODEL})": metric.reason,
        })

    excelUtils.write_to_excel(excel_path, results)
    print(f"Results written to {excel_path}")


if __name__ == "__main__":
    main()
