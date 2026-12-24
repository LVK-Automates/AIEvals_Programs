import asyncio
import os

from dotenv import load_dotenv
from openai import AsyncOpenAI
from openpyxl import load_workbook
from openpyxl.styles import Alignment
from ragas.embeddings.base import embedding_factory
from ragas.llms import llm_factory
from ragas.metrics.collections import AnswerRelevancy

LLM_MODEL = "gpt-5.5"
EMBEDDING_MODEL = "text-embedding-3-small"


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
    llm = llm_factory(LLM_MODEL, client=client)
    embeddings = embedding_factory("openai", model=EMBEDDING_MODEL, client=client)
    scorer = AnswerRelevancy(llm=llm, embeddings=embeddings)

    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    excel_path = os.path.join(project_root, "testdata", "answer_relevancy_testdata.xlsx")
    if not os.path.exists(excel_path):
        raise FileNotFoundError(f"Test data not found: {excel_path}")

    test_data = ExcelUtils.read_from_excel(excel_path)

    results = []
    for i, row in enumerate(test_data, start=1):
        result = await scorer.ascore(user_input=row["question"], response=row["actual_output"])
        score = round(result.value, 2)
        print(result.reason)

        print(f"Test {i}: {row['question']}")
        print(f"RAGAS Answer Relevancy: {score}\n")

        results.append({
            "row_num": row["row_num"],
            f"ragas_score({LLM_MODEL})": score,
            f"reason({LLM_MODEL})": str(result.reason) if result.reason else "",
        })


    ExcelUtils.write_to_excel(excel_path, results)
    print(f"Results written to {excel_path}")


if __name__ == "__main__":
    asyncio.run(main())