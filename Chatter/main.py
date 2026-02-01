import os
import sys

from langchain_openai import ChatOpenAI
from openai import OpenAI
from vectorize import retriever  # Import the retriever from vectorize.py


# Load API key from environment variable
api_key = os.environ.get("OPENAI_API_KEY")
if not api_key:
    raise RuntimeError(
        "OPENAI_API_KEY environment variable not set.\n"
        "Add your key to a .env file at the project root or export it in your shell."
    )

def main():
    print("Welcome to the RAG Assistant. Type 'exit' to quit.\n")

    llm = ChatOpenAI(openai_api_key=api_key, model="gpt-4.1-mini", temperature=0.3)
    
    while True:
        user_input = input("You: ").strip()
        if user_input.lower() == "exit":
            print("Exiting…")
            break

        # get relevant documents
        relevant_docs = retriever.get_relevant_documents(user_input)
        retrieved_context = "\n\n".join([doc.page_content for doc in relevant_docs])

        # system prompt
        system_prompt = (
            "You are a helpful assistant. "
            "Use ONLY the following knowledge base context to answer the user. "
            "If the answer is not in the context, say you don't know.\n\n"
            f"Context:\n{retrieved_context}"
        )

        # messages for LLM 
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_input}
        ]

        # generate response
        response = llm.invoke(messages)
        assistant_message = response.content.strip()
        print(f"\nAssistant: {assistant_message}\n")

if __name__ == "__main__":
    main()