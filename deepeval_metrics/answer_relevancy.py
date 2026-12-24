import os
from deepeval.metrics import AnswerRelevancyMetric
from deepeval.test_case import LLMTestCase
from dotenv import load_dotenv


load_dotenv()
print(os.getenv("OPENAI_API_KEY") is not None)
metric = AnswerRelevancyMetric(threshold=0.7, model="gpt-4o-mini", include_reason=True)

question = "What is Selenium Grid?"

answers = {
    "Relevant": "Selenium Grid lets you run tests in parallel across multiple browsers, operating systems, and machines. TestNG can also help in running tests in parallel",
    "Irrelevant": "Python is a popular programming language used for data science and web development.",
}

for label, answer in answers.items():
    metric.measure(LLMTestCase(input=question, actual_output=answer))
    print(f"{label} -> Score: {metric.score} | Passed: {metric.is_successful()}")
    print(f"Reason: {metric.reason}\n")