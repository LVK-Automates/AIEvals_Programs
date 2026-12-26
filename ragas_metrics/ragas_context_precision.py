import asyncio
import os

from dotenv import load_dotenv
from openai import AsyncOpenAI
from openpyxl import load_workbook
from openpyxl.styles import Alignment
from ragas.llms import llm_factory
from ragas.metrics.collections import ContextPrecision

MODEL = "gpt-5.5"
PRINT_PROMPTS = True  # print the metric's prompt attributes once, to see what the LLM is asked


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


async def main():
    load_dotenv()

    client = AsyncOpenAI()
    llm = llm_factory(MODEL, client=client)
    scorer = ContextPrecision(llm=llm)

    if PRINT_PROMPTS:
        for name in dir(scorer):
            if "prompt" in name.lower() and not name.startswith("_"):
                print(f"--- {name} ---")
                print(getattr(scorer, name))
                print()

    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    excel_path = os.path.join(project_root, "testdata", "contextual_precision_testdata.xlsx")
    if not os.path.exists(excel_path):
        raise FileNotFoundError(f"Test data not found: {excel_path}")

    test_data = ExcelUtils.read_from_excel(excel_path)

    results = []
    for i, row in enumerate(test_data, start=1):
        # one chunk per line in the Excel cell; list order = retriever's ranking
        chunks = [c.strip() for c in row["retrieval_context"].split("\n") if c.strip()]

        result = await scorer.ascore(
            user_input=row["question"],
            reference=row["expected_output"],
            retrieved_contexts=chunks,
        )
        score = round(result.value, 2)

        print(f"Test {i}: {row['question']}")
        print(f"RAGAS Context Precision: {score}\n")

        results.append({"row_num": row["row_num"], f"ragas_score({MODEL})": score})

    ExcelUtils.write_to_excel(excel_path, results)
    print(f"Results written to {excel_path}")


if __name__ == "__main__":
    asyncio.run(main())
