"""
agent.py - Agentic RAG query loop with citation tracking.
Usage: python agent.py --query "What are the key findings?"
"""
import argparse, os, json
import chromadb
from chromadb.utils import embedding_functions
import anthropic

CHROMA_PATH = "./chroma_db"
COLLECTION = "rag_documents"
client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY", ""))

def get_collection():
    db = chromadb.PersistentClient(path=CHROMA_PATH)
    ef = embedding_functions.DefaultEmbeddingFunction()
    return db.get_or_create_collection(COLLECTION, embedding_function=ef)

def retrieve(query: str, n: int = 5) -> list[dict]:
    col = get_collection()
    results = col.query(query_texts=[query], n_results=min(n, col.count() or 1))
    chunks = []
    for doc, meta in zip(results["documents"][0], results["metadatas"][0]):
        chunks.append({"text": doc, "source": meta.get("source", "unknown")})
    return chunks

TOOLS = [{
    "name": "search_documents",
    "description": "Search the indexed documents for relevant context. Use this when you need information to answer the query.",
    "input_schema": {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Search query"},
            "n_results": {"type": "integer", "description": "Number of results (default 5)", "default": 5}
        },
        "required": ["query"]
    }
}]

def run_agent(user_query: str) -> str:
    print(f"\n[Agent] Query: {user_query}\n")
    messages = [{"role": "user", "content": user_query}]
    system = """You are a research assistant with access to a document index.
Use the search_documents tool to find relevant context before answering.
Always cite your sources using [Source: filename] notation.
If you can't find relevant information, say so clearly."""

    for _ in range(5):
        response = client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=1500,
            system=system,
            tools=TOOLS,
            messages=messages,
        )
        if response.stop_reason == "end_turn":
            text = next((b.text for b in response.content if hasattr(b, "text")), "")
            return text
        tool_uses = [b for b in response.content if b.type == "tool_use"]
        if not tool_uses:
            break
        messages.append({"role": "assistant", "content": response.content})
        tool_results = []
        for tool_use in tool_uses:
            if tool_use.name == "search_documents":
                query = tool_use.input.get("query", user_query)
                n = tool_use.input.get("n_results", 5)
                chunks = retrieve(query, n)
                print(f"  [Tool] search_documents('{query}') -> {len(chunks)} chunks")
                result = json.dumps(chunks)
                tool_results.append({"type": "tool_result", "tool_use_id": tool_use.id, "content": result})
        messages.append({"role": "user", "content": tool_results})
    return "Agent loop ended without a final answer."

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--query", required=True)
    args = p.parse_args()
    answer = run_agent(args.query)
    print("\n" + "="*60)
    print(answer)
    print("="*60)
