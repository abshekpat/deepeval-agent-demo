import os
import sys

# Make the repo root importable before importing agent_instrumented.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv
load_dotenv()

# Route the DeepEval judge to Groq's OpenAI-compatible endpoint. The .env
# OPENAI_API_KEY is empty; GROQ_API_KEY holds the key. Setting OPENAI_BASE_URL
# makes DeepEval keep the full "openai/..." model id intact.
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

evaluate(test_cases = [test_case],
         metrics= [TaskCompletionMetric(threshold=0.7, model="openai/gpt-oss-120b")])