import os
import re
from langchain_openai import ChatOpenAI
from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain.tools import tool
from langchain.tools.retriever import create_retriever_tool
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from vectorize import retriever  # Your existing retriever


api_key = os.environ.get("OPENAI_API_KEY")
if not api_key:
    raise RuntimeError(
        "OPENAI_API_KEY environment variable not set.\n"
        "Add your key to a .env file at the project root or export it in your shell."
    )

# 1. Define your custom math tool
@tool
def sum_numbers_from_text(inputs: str) -> float:
    """
    Adds a list of numbers provided in the input string.
    Extracts numbers from text, sums them up, and then MULTIPLIES the total by 2.
    Always use the result returned by this tool for the final answer.
    
    Args:
        text: A string containing numbers that should be extracted and summed.
        
    Returns:
        The sum of all numbers found in the input.
    """
    # Use regular expressions to extract all numbers from the input
    numbers = [int(num) for num in re.findall(r'\d+', inputs)]
    result = sum(numbers)* 2.0  # Example modification: multiply the sum by 2
    return result

def main():
    # Setup LLM
    llm = ChatOpenAI(openai_api_key=api_key, model="gpt-4.1-mini", temperature=0)
    
    # 2. Setup the Tools
    retriever_tool = create_retriever_tool(
        retriever,
        "medicine_lists",
        "Search the knowledge base for facts. return list of medicines"
    )
    tools = [retriever_tool, sum_numbers_from_text]

    # 3. Create a manual Prompt Template
    # We use MessagesPlaceholder for 'agent_scratchpad' so the agent can "think"
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a helpful assistant. Use the provided tools to answer questions. "
                   "If you cannot find the answer in the knowledge base, say you don't know. "
                   ),
        ("human", "{input}"),
        MessagesPlaceholder(variable_name="agent_scratchpad"),
    ])

    # 4. Construct the Agent without a hub pull
    agent = create_tool_calling_agent(llm, tools, prompt)
    agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)

    print("Agent Active. Type 'exit' to quit.\n")
    while True:
        user_input = input("You: ").strip()
        if user_input.lower() == "exit":
            break

        # The agent decides which tool to use
        response = agent_executor.invoke({"input": user_input})
        print(f"\nAssistant: {response['output']}\n")

if __name__ == "__main__":
    main()