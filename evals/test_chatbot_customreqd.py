import sys, os

sys.path.insert( 0, os.path.dirname( os.path.dirname( os.path.abspath( __file__ ) ) ) )

from dotenv import load_dotenv
load_dotenv()
os.environ["USE_ANTHROPIC_MODEL"] = "yes"

# chatbot.py speaks the OpenAI protocol; point it at Groq's OpenAI-compatible
# endpoint. Judges are unaffected: USE_ANTHROPIC_MODEL above routes them to
# Claude before DeepEval ever consults OPENAI_BASE_URL.
os.environ.setdefault("OPENAI_BASE_URL", "https://api.groq.com/openai/v1")
os.environ["CHATBOT_MODEL"] = "openai/gpt-oss-120b"

from deepeval.evaluate import evaluate
from deepeval.metrics import GEval, ConversationalGEval
from deepeval.test_case import Turn, ConversationalTestCase, MultiTurnParams

from chatbot import chat

turns = []
history = []
for user_msg in [
        "Hi! I placed an order last week, the order ID is ORD-1042.",

        "Is it going to arrive on time?",
        "What was the ETA you just mentioned?",   # tests memory retention
        "Can I upgrade to express shipping?",
    ]:
       reply,history, _  = chat(user_msg,history)
       turns.append(Turn(role="user",content=user_msg))
       turns.append(Turn(role="assistant",content=reply))

correctness = ConversationalGEval(
    name = "Correctness",
    criteria=(
         "Did the chatbot fully resolve the customer's issue? "
      "It should use tools when needed and provide accurate answers."
    ),
    model="claude-haiku-4.5",
    threshold=0.80,
    evaluation_params=[
        MultiTurnParams.ROLE,
        MultiTurnParams.CONTENT,
         ])


test_case = ConversationalTestCase(
    turns = turns
)

evaluate(test_cases = [test_case], metrics = [correctness])