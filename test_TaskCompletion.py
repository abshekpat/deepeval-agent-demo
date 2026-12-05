import os

from dotenv import load_dotenv
load_dotenv()

# The judge model `openai/gpt-oss-120b` is Groq's model id, so route the
# OpenAI client at Groq's OpenAI-compatible endpoint. Setting OPENAI_BASE_URL
# also makes DeepEval keep the full "openai/..." model name intact.
if not os.environ.get("OPENAI_API_KEY"):
    os.environ["OPENAI_API_KEY"] = os.environ.get("GROQ_API_KEY", "")
os.environ.setdefault("OPENAI_BASE_URL", "https://api.groq.com/openai/v1")

from deepeval.evaluate import evaluate
from deepeval.metrics import TaskCompletionMetric
from deepeval.test_case import LLMTestCase
from agent_instrumented import support_agent

actual_output = support_agent("Where is my order ORD-1042?")

test_case = LLMTestCase(
    input = "Where is my order ORD-1042?",
    actual_output = actual_output
)

evaluate(test_cases=[test_case],
         metrics= [TaskCompletionMetric(threshold=0.7, model="openai/gpt-oss-120b")])
