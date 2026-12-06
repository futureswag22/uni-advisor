from typing import List
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, ToolMessage

from prompts import SYSTEM_PROMPT, SUMMARY_PROMPT
from tools import calculate_gpa, lookup_course_and_slots, book_advising_slot
from rag import search_university_policies

load_dotenv()

MODEL_NAME = "gemini-3.5-flash-lite"
MAX_ITERATIONS = 6

TOOLS = [
    calculate_gpa,
    lookup_course_and_slots,
    book_advising_slot,
    search_university_policies,
]
TOOL_MAP = {t.name: t for t in TOOLS}


# Pydantic schema for structured output (Requirement 4.4)
class SessionSummary(BaseModel):
    student_goal: str = Field(..., description="Main goal or request from the student")
    actions_taken: List[str] = Field(..., description="Tools called or actions completed")
    policy_sources_cited: List[str] = Field(default_factory=list, description="Policy filenames cited, if any")
    next_steps: str = Field(..., description="Recommended next steps for the student")


def extract_text(content) -> str:
    """Safely convert Gemini response content (str or list of blocks) to plain text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and "text" in item:
                parts.append(item["text"])
        return "\n".join(parts)
    return str(content)


def build_agent():
    llm = ChatGoogleGenerativeAI(model=MODEL_NAME)
    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        MessagesPlaceholder("messages"),
    ])
    agent_chain = prompt | llm.bind_tools(TOOLS)
    structured_llm = llm.with_structured_output(SessionSummary)
    return agent_chain, structured_llm


def run_agent_turn(agent_chain, chat_history: list, user_goal: str) -> str:
    """Run one autonomous perceive-reason-act-observe loop with iteration limit."""
    print(f"\n[PERCEIVE] Goal received: {user_goal}")
    chat_history.append(HumanMessage(content=user_goal))

    for step in range(1, MAX_ITERATIONS + 1):
        print(f"[REASON/PLAN] Iteration {step}/{MAX_ITERATIONS}...")
        try:
            ai_msg = agent_chain.invoke({"messages": chat_history})
        except Exception as e:
            error_text = f"Model error occurred: {e}"
            print(f"[ERROR] {error_text}")
            return error_text

        chat_history.append(ai_msg)

        # Stop condition: model decided no more tools are needed
        if not ai_msg.tool_calls:
            final_answer = extract_text(ai_msg.content)
            print("[TERMINATE] Goal completed. Returning final response.\n")
            return final_answer

        # Act & Observe for each tool chosen by the agent
        for call in ai_msg.tool_calls:
            tool_name = call["name"]
            tool_args = call["args"]
            call_id = call["id"]

            print(f"[ACT] Calling tool '{tool_name}' with args: {tool_args}")
            tool_fn = TOOL_MAP.get(tool_name)

            if not tool_fn:
                observation = f"Error: Tool '{tool_name}' does not exist."
            else:
                try:
                    observation = str(tool_fn.invoke(tool_args))
                except Exception as e:
                    observation = f"Error executing '{tool_name}': {e}"

            preview = observation.replace("\n", " ")[:180]
            print(f"[OBSERVE] {preview}{'...' if len(observation) > 180 else ''}")

            # Update short-term memory with the tool observation
            chat_history.append(ToolMessage(content=observation, tool_call_id=call_id))

    print("[TERMINATE] Reached maximum iteration limit.")
    return "I reached the maximum number of reasoning steps. Please clarify or break down your request."


def main():
    agent_chain, structured_llm = build_agent()
    chat_history = []  # Short-term conversation memory

    print("=" * 60)
    print("  UniAdvisor - Autonomous Student-Support Agent (Gemini)")
    print("  Commands: type 'summary' for structured JSON report, 'exit' to quit")
    print("=" * 60)

    while True:
        try:
            user_input = input("\nYou: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!")
            break

        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break

        if user_input.lower() == "summary":
            if not chat_history:
                print("No conversation yet to summarize.")
                continue
            print("\n[STRUCTURED OUTPUT] Generating Pydantic SessionSummary...")
            try:
                summary = structured_llm.invoke([
                    ("system", SUMMARY_PROMPT),
                    ("human", "\n".join(f"{m.type}: {extract_text(m.content)}" for m in chat_history)),
                ])
                print(summary.model_dump_json(indent=2))
            except Exception as e:
                print(f"Error generating summary: {e}")
            continue

        reply = run_agent_turn(agent_chain, chat_history, user_input)
        print(f"UniAdvisor: {reply}")


if __name__ == "__main__":
    main()
