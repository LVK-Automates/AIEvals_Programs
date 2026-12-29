import asyncio
import importlib
import inspect
import os
import pkgutil
import sys

from dotenv import load_dotenv
from openai import AsyncOpenAI
from ragas.llms import llm_factory
from ragas.metrics.collections import ContextRelevance

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
from excelutils.excel_utils import excelUtils  # noqa: E402

MODEL = "gpt-5.5"
TESTDATA_FILE = "contextual_relevancy_testdata.xlsx"
PRINT_PROMPTS = True  # save the metric source (with its prompt templates) to ragas_prompts.txt


async def main():
    load_dotenv()

    client = AsyncOpenAI()
    llm = llm_factory(MODEL, client=client)
    scorer = ContextRelevance(llm=llm)

    if PRINT_PROMPTS:
        cls = type(scorer)
        package = importlib.import_module(cls.__module__.rsplit(".", 1)[0])
        out = [f"Module: {cls.__module__}", inspect.getsource(sys.modules[cls.__module__])]
        # prompts may live in a helper module of the same package
        for mod in pkgutil.iter_modules(package.__path__):
            out.append(f"\n===== {package.__name__}.{mod.name} =====")
            try:
                out.append(inspect.getsource(importlib.import_module(f"{package.__name__}.{mod.name}")))
            except Exception as exc:
                out.append(f"(could not read: {exc})")
        prompts_path = os.path.join(PROJECT_ROOT, "ragas_prompts.txt")
        with open(prompts_path, "w", encoding="utf-8") as f:
            f.write("\n".join(out))
        print(f"Metric source saved to {prompts_path}")

    excel_path = os.path.join(PROJECT_ROOT, "testdata", TESTDATA_FILE)
    if not os.path.exists(excel_path):
        raise FileNotFoundError(f"Test data not found: {excel_path}")

    test_data = excelUtils.read_from_excel(excel_path)

    results = []
    for i, row in enumerate(test_data, start=1):
        result = await scorer.ascore(
            user_input=row["question"],
            retrieved_contexts=excelUtils.split_lines(row["retrieval_context"]),
        )
        score = round(result.value, 2)

        print(f"Test {i}: {row['question']}")
        print(f"RAGAS Context Relevance: {score}\n")

        results.append({"row_num": row["row_num"], f"ragas_score({MODEL})": score})

    excelUtils.write_to_excel(excel_path, results)
    print(f"Results written to {excel_path}")


if __name__ == "__main__":
    asyncio.run(main())
