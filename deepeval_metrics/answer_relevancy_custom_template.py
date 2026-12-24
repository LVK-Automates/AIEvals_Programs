import os
from typing import List

from dotenv import load_dotenv
from openpyxl import load_workbook
from openpyxl.styles import Alignment
from deepeval.metrics import AnswerRelevancyMetric
from deepeval.metrics.answer_relevancy import AnswerRelevancyTemplate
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


class BankingAnswerRelevancyTemplate(AnswerRelevancyTemplate):
    """Banking-domain template: yes / idk / no verdicts.

    yes -> directly answers the customer's question
    idk -> not a direct answer, but relevant banking context (still counts as relevant)
    no  -> unrelated to the question or to banking (counts against the score)
    """

    @staticmethod
    def generate_statements(actual_output: str, **kwargs):
        return f"""You are evaluating the reply of a banking customer-support assistant.
Break the text into a list of short, self-contained factual statements.
Keep every number, rate, tenure and condition exactly as written.

Example text:
Our FD rate is 7.1% for senior citizens and 6.6% for others. We also offer a platinum credit card with lounge access.

Example JSON:
{{
    "statements": [
        "The FD rate is 7.1% for senior citizens.",
        "The FD rate is 6.6% for other customers.",
        "The bank offers a platinum credit card with lounge access."
    ]
}}
===== END OF EXAMPLE ======

Return ONLY valid JSON with the key "statements".

Text:
{actual_output}

JSON:
"""

    @staticmethod
    def generate_verdicts(input: str, statements: List[str], **kwargs):
        return f"""You are judging a banking customer-support assistant.
For each statement, decide whether it is relevant to the customer's question.

Rules:
- The examples are only for illustration. Judge ONLY the question and statements given after them.
- Judge each statement on its own, using only the text provided. Do not assume facts.

Verdicts (exactly 'yes', 'idk' or 'no'):
- 'yes': directly answers the question.
- 'idk': does not directly answer the question, but is banking information about the same product,
  account or topic: other rates, tenures, limits, charges, penalties, eligibility, notifications,
  or next steps. Extra banking context like this is acceptable.
- 'no': NOT banking information (trivia, travel, company history, small talk), or about a different,
  unconnected banking product or service.
When unsure between 'idk' and 'no', choose 'idk' if the statement is banking information about the
same product or topic as the question.

Give a 'reason' ONLY for 'no'.
Return ONLY valid JSON with the key "verdicts", one entry per statement, in the same order.

Example 1
Question: What is the interest rate for FD?
Statements:
["The FD rate is 7.1% for senior citizens.", "RD rates are 6.6% for a 17 month tenure.",
 "Premature FD withdrawal may attract a penalty.", "The best time to visit Goa is November to February.",
 "Our bank was founded in 1985."]
JSON:
{{"verdicts": [{{"verdict": "yes"}}, {{"verdict": "idk"}}, {{"verdict": "idk"}},
 {{"verdict": "no", "reason": "Travel advice is unrelated to banking and to the FD rate question."}},
 {{"verdict": "no", "reason": "The bank's founding year does not address the FD rate question."}}]}}

Example 2
Question: Can I open an FD for 13 months?
Statements:
["Yes, a 13 month FD is available.", "The rate for a 13 month FD is 6.8%.",
 "The rate for a 24 month FD is 7.0%.", "Senior citizens get an extra 0.5% on FDs.",
 "RD is also available from 6 months."]
JSON:
{{"verdicts": [{{"verdict": "yes"}}, {{"verdict": "yes"}}, {{"verdict": "idk"}},
 {{"verdict": "idk"}}, {{"verdict": "idk"}}]}}
===== END OF EXAMPLES ======

Question:
{input}

Statements:
{statements}

JSON:
"""

    @staticmethod
    def generate_reason(irrelevant_statements: List[str], input: str, score: float, **kwargs):
        return f"""Explain the answer relevancy score for a banking assistant's reply.
Score range is 0 to 1; a higher score means the reply stays on the customer's question and on banking.
Use the irrelevant statements (if any) to justify the score. If there are none, say the reply is
fully relevant. Do not mention 'score' as a variable; refer to it as "the score".
Return ONLY valid JSON with the key "reason".

Example JSON:
{{
    "reason": "The score is <score> because <your reason, citing the irrelevant statements>."
}}
===== END OF EXAMPLE ======

Score: {score}

Customer question:
{input}

Irrelevant statements:
{irrelevant_statements}

JSON:
"""


def main():
    load_dotenv()

    metric = AnswerRelevancyMetric(
        threshold=0.7,
        model="gpt-5.5",
        include_reason=True,
        evaluation_template=BankingAnswerRelevancyTemplate,
    )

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
        for statement, verdict in zip(metric.statements, metric.verdicts):
            print(f"  {verdict.verdict} | {statement}")
        print(f"Score: {metric.score} | Passed: {metric.is_successful()}")
        print(f"Reason: {metric.reason}\n")

        results.append({
            "row_num": row["row_num"],
            "custom_score": round(metric.score, 2),
            "custom_passed": "PASS" if metric.is_successful() else "FAIL",
            "custom_reason": metric.reason,
        })

    ExcelUtils.write_to_excel(excel_path, results)
    print(f"Results written to {excel_path}")


if __name__ == "__main__":
    main()