import os
import sys
sys.path.insert( 0, os.path.dirname( os.path.dirname( os.path.abspath( __file__ ) ) ) )

from dotenv import load_dotenv
load_dotenv()

# The judge models are Claude, served through the Anthropic-compatible
# endpoint in ANTHROPIC_BASE_URL. Force DeepEval's native Anthropic path
# (otherwise it routes "claude-*" to LiteLLM) and leave OPENAI_BASE_URL
# unset, since its presence disables DeepEval's provider inference.
os.environ["USE_ANTHROPIC_MODEL"] = "yes"
os.environ.pop("OPENAI_BASE_URL", None)

from deepeval.contextvars import get_current_golden
from deepeval.dataset import EvaluationDataset, Golden
from deepeval.metrics import PromptAlignmentMetric, StepEfficiencyMetric, AnswerRelevancyMetric
from deepeval.tracing import observe, update_current_trace
from agent_instrumented import support_agent as _support_agent


@observe(name="support_agent")
def support_agent(user_input: str) -> str:
    return _support_agent( user_input )

answer_relevancy = AnswerRelevancyMetric(threshold = 0.7, model = "claude-haiku-4.5")
step_efficiency = StepEfficiencyMetric(threshold=0.5,model = "claude-haiku-4.5")

prompt_alignment = PromptAlignmentMetric(
    prompt_instructions=[
        "You are a friendly customer-support agent. "
        "Keep replies short and helpful."
    ], threshold= 0.7, model = "claude-haiku-4.5"
)


dataset = EvaluationDataset(goldens = [

    Golden(input = "Where is my order ORD-1042?"),
    Golden( input="What's the refund policy for electronics?" ),
    Golden( input="I want to return order ORD-2099, what should I do?" )

])

for golden in dataset.evals_iterator(metrics = [prompt_alignment,step_efficiency,answer_relevancy]):
    support_agent(golden.input)


    #sample output -
