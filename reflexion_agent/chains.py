
import datetime
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI

from reflexion_agent.schemas import AnswerQuestions, ReviseAnswer

# Load environment variables
load_dotenv()

api_key = os.getenv("GOOGLE_API_KEY")

if not api_key:
    raise ValueError("GOOGLE_API_KEY is missing. Check your .env file.")

# Initialize LLM
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=api_key,
)

# Common prompt
actor_prompt_template = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are an expert researcher.
Current time: {time}

1. {first_instruction}
2. Reflect and critique your answer. Be severe to maximize improvement.
3. Recommend search queries to research information and improve your answer.""",
        ),
        MessagesPlaceholder(variable_name="messages"),
        ("system", "Answer the user's question above using the required format."),
    ]
).partial(
    time=lambda: datetime.datetime.now().isoformat()
)

# First responder
first_responder_prompt_template = actor_prompt_template.partial(
    first_instruction="Provide a detailed ~250 word answer."
)

first_responder = (
    first_responder_prompt_template
    | llm.bind_tools(
        tools=[AnswerQuestions],
        tool_choice="AnswerQuestions",
    )
)

# Revisor
revise_instructions = """Revise your previous answer using the new information.

- Use the previous critique to add important information.
- Include numerical citations in your revised answer.
- Add a References section at the bottom.
- Keep the answer within 250 words, excluding references.
"""

revisor_prompt_template = actor_prompt_template.partial(
    first_instruction=revise_instructions
)

revisor = (
    revisor_prompt_template
    | llm.bind_tools(
        tools=[ReviseAnswer],
        tool_choice="ReviseAnswer",
    )
)


if __name__ == "__main__":
    human_message = HumanMessage(
        content=(
            "Write about AI-Powered SOC / autonomous SOC problem domain, "
            "list startups that do that and raised capital."
        )
    )

    response = first_responder.invoke(
        {"messages": [human_message]}
    )

    print(response.tool_calls)
