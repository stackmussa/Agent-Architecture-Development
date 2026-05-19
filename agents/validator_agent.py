"""
Validator Agent Node.

This agent evaluates the gathered research for quality, relevance,
and accuracy before passing it to the Synthesis Agent. It checks
if the research findings adequately answer the user's query.
"""

import os
from dotenv import load_dotenv
from pathlib import Path
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage
from state import AgentState

load_dotenv(dotenv_path=Path(__file__).resolve().parent.parent / ".env")

api_key = os.getenv("GROQ_API_KEY")
model_name = "llama-3.1-8b-instant"

def validator_agent(state: AgentState) -> dict:
    """
    Evaluates whether the research findings adequately answer the query.

    Args:
        state (AgentState): The current state containing the query, research findings,
                            and the confidence score.

    Returns:
        dict: A partial state dictionary updating only 'validation_result' to 
              either 'sufficient' or 'insufficient'.
    """
    query = state.get("query", "")
    findings = state.get("research_findings", "")
    confidence = state.get("confidence_score", 0.0)

    llm = ChatGroq(
        model=model_name,
        groq_api_key=api_key,
        temperature=0.0
    )

    # Define system prompt enforcing strict literal output
    system_prompt = (
        "You are a Validator Agent for a research assistant.\n"
        "Your task is to evaluate whether the provided research findings adequately "
        "and completely answer the user's query.\n"
        "Consider the completeness, relevance, and the self-reported confidence score of the research.\n\n"
        "Reply with EXACTLY one of the following strings:\n"
        "sufficient\n"
        "insufficient\n\n"
        "Do not include any other text, punctuation, or explanations in your response."
    )

    # Build the evaluation context for the human message
    human_content = (
        f"User Query: {query}\n\n"
        f"Self-Reported Confidence Score: {confidence}/10.0\n\n"
        f"Research Findings:\n{findings}\n\n"
        "Based on the above, is the research sufficient to answer the query?"
    )

    # Prepare message list
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=human_content)
    ]

    # Invoke the model to classify the research
    response = llm.invoke(messages)

    # Parse and clean the output from the model
    result = str(response.content).strip().lower()

    # Ensure the result matches one of the two allowed values exactly.
    # Fallback to insufficient if the model outputs something unexpected.
    if result not in ["sufficient", "insufficient"]:
        result = "insufficient"

    # Return the partial state dictionary updating only the validation_result
    return {"validation_result": result}
