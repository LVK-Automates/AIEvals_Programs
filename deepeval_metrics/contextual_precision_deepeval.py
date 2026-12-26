import os

from dotenv import load_dotenv
from openpyxl import load_workbook
from openpyxl.styles import Alignment
from deepeval.metrics import ContextualPrecisionMetric
from deepeval.test_case import LLMTestCase

MODEL = "gpt-5.5"
THRESHOLD = 0.7  # DeepEval default
APPROACH = "contextual_precision_default"  # column prefix


class ExcelUtils:
    @staticmethod
    def read_from_excel(file_path, sheet_name=None):
        """Read an Excel sheet and return a list of dicts, one per row (with 'row_num')."""
        workbook = load_workbook(file_path, data_only=True)
        sheet = workbook[sheet_name] if sheet_name else workbook.active

        rows = sheet.iter_rows(values_only=True)
        headers = [str(h).strip() for h in next(rows)]

        data = []
        for row_num, row in enumerate(rows, start=2):
            if all(cell is None or str(cell).strip() == "" for cell in row):
                continue
            record = {h: str(v).strip() if v is not None else "" for h, v in zip(headers, row)}
            record["row_num"] = row_num
            data.append(record)
        return data

    @staticmethod
    def write_to_excel(file_path, results, sheet_name=None):
        """Write result columns back into the same sheet (header match ignores case)."""
        workbook = load_workbook(file_path)
        sheet = workbook[sheet_name] if sheet_name else workbook.active

        header_cols = {
            str(cell.value).strip().lower(): cell.column
            for cell in sheet[1]
            if cell.value is not None
        }

        for result in results:
            for key, value in result.items():
                if key == "row_num":
                    continue
                if key.lower() not in header_cols:
                    col = sheet.max_column + 1
                    sheet.cell(row=1, column=col, value=key)
                    header_cols[key.lower()] = col
                cell = sheet.cell(row=result["row_num"], column=header_cols[key.lower()], value=value)
                cell.alignment = Alignment(wrap_text=True, vertical="top")

        workbook.save(file_path)


def main():
    load_dotenv()

    # verbose_mode=True prints the intermediate steps (verdict per chunk) to the console
    metric = ContextualPrecisionMetric(
        threshold=THRESHOLD, model=MODEL, include_reason=True, verbose_mode=True
    )

    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    excel_path = os.path.join(project_root, "testdata", "contextual_precision_testdata.xlsx")
    if not os.path.exists(excel_path):
        raise FileNotFoundError(f"Test data not found: {excel_path}")

    test_data = ExcelUtils.read_from_excel(excel_path)

    results = []
    for i, row in enumerate(test_data, start=1):
        # one chunk per line in the Excel cell; list order = retriever's ranking
        chunks = [c.strip() for c in row["retrieval_context"].split("\n") if c.strip()]

        test_case = LLMTestCase(
            input=row["question"],
            actual_output=row["actual_output"],
            expected_output=row["expected_output"],
            retrieval_context=chunks,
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

    ExcelUtils.write_to_excel(excel_path, results)
    print(f"Results written to {excel_path}")


if __name__ == "__main__":
    main()
