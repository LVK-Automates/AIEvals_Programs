import os
import sys

from dotenv import load_dotenv
from deepeval.metrics import ContextualRelevancyMetric
from deepeval.test_case import LLMTestCase

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
from excelutils.excel_utils import excelUtils  # noqa: E402

MODEL = "gpt-5.5"
THRESHOLD = 0.7  # DeepEval default is 0.5
APPROACH = "contextual_relevancy"  # column prefix
TESTDATA_FILE = "contextual_relevancy_testdata.xlsx"


def main():
    load_dotenv()

    # verbose_mode=True prints the intermediate steps (statements and verdicts) to the console
    metric = ContextualRelevancyMetric(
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
            actual_output=row["actual_output"],  # required, not used in the score
            retrieval_context=excelUtils.split_lines(row["retrieval_context"]),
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
