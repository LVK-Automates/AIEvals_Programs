import os

from dotenv import load_dotenv
from openpyxl import load_workbook
from openpyxl.styles import Alignment
from deepeval.metrics import AnswerRelevancyMetric
from deepeval.test_case import LLMTestCase


class ExcelUtils:
    @staticmethod
    def read_from_excel(file_path, sheet_name=None):
        """Read an Excel sheet and return a list of dicts, one per row.

        The first row is treated as the header (e.g. question, actual_output).
        Values are stripped of extra spaces and blank rows are skipped.
        Each dict also carries 'row_num' (the Excel row) so results can be written back.
        """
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
        """Write result columns back into the same sheet.

        results: list of dicts, each with 'row_num' plus the columns to write,
        e.g. {'row_num': 2, 'score': 0.9, 'passed': True, 'reason': '...'}.
        Header names are matched ignoring case (so an existing 'Reason' column is reused);
        missing columns are added to the header row.
        """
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

    metric = AnswerRelevancyMetric(threshold=0.7, model="gpt-5.5", include_reason=True)

    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    excel_path = os.path.join(project_root, "testdata", "answer_relevancy_testdata.xlsx")
    if not os.path.exists(excel_path):
        raise FileNotFoundError(f"Test data not found: {excel_path}")

    test_data = ExcelUtils.read_from_excel(excel_path)

    results = []
    for i, row in enumerate(test_data, start=1):
        test_case = LLMTestCase(input=row["question"], actual_output=row["actual_output"])
        metric.measure(test_case)

        print(f"Test {i}: {row['question']}")
        print(f"Score: {metric.score} | Passed: {metric.is_successful()}")
        print(f"Reason: {metric.reason}\n")

        results.append({
            "row_num": row["row_num"],
            "score": round(metric.score, 2),
            "passed": "PASS" if metric.is_successful() else "FAIL",
            "reason": metric.reason,
        })

    ExcelUtils.write_to_excel(excel_path, results)
    print(f"Results written to {excel_path}")


if __name__ == "__main__":
    main()