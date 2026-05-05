from sentence_transformers import SentenceTransformer
from pinecone import Pinecone
from openai import OpenAI
from dotenv import load_dotenv
import os
load_dotenv()
# -------------------------------
# 1. Initialize Dependencies
# -------------------------------
def init_model():
    return SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')


def init_pinecone(api_key, index_name):
    pc = Pinecone(api_key=api_key)
    return pc.Index(index_name)


def init_llm(api_key):
    return OpenAI(api_key=api_key)


# -------------------------------
# 2. Embedding Function
# -------------------------------
def embed_query(model, query):
    return model.encode(query).tolist()


# -------------------------------
# 3. Retrieval Function
# -------------------------------
def retrieve_context(index, query_embedding, top_k=3):
    response = index.query(
        vector=query_embedding,
        top_k=top_k,
        include_metadata=True
    )

    matches = response.matches

    context = "\n".join([
        m.metadata.get("text", "") for m in matches
    ])

    return context, matches


# -------------------------------
# 4. Prompt Builder
# -------------------------------
def build_prompt(query, context):
    return f"""
Answer the question using the context below.

Context:
{context}

Question:
{query}

Answer:
"""


# -------------------------------
# 5. LLM Call
# -------------------------------
def generate_answer(client, prompt, model="gpt-4o-mini"):
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3
    )

    return response.choices[0].message.content


# -------------------------------
# 6. Single Query Pipeline
# -------------------------------
def run_rag_pipeline(query, model, index, client):
    query_embedding = embed_query(model, query)

    context, matches = retrieve_context(index, query_embedding)

    prompt = build_prompt(query, context)

    answer = generate_answer(client, prompt)

    return {
        "query": query,
        "context": context,
        "answer": answer,
        "matches": matches
    }


# -------------------------------
# 7. Multi Query Pipeline
# -------------------------------
def run_batch_rag(queries, model, index, client):
    results = []

    for query in queries:
        result = run_rag_pipeline(query, model, index, client)
        results.append(result)

    return results


# -------------------------------
# 8. Pretty Print Results
# -------------------------------
def print_results(results):
    for i, res in enumerate(results, 1):
        print(f"\n{'='*40}")
        print(f"Query {i}: {res['query']}")
        print(f"Answer : {res['answer']}")
        
        
# -------------------------------
# 8. Main Method
# -------------------------------
def main():
  
    hf_token_key = os.getenv("HF_TOKEN")
    INDEX_NAME = "working-with-pinecone"
    openai_key=os.getenv("OPENAI_API_KEY")
    pinecone_key=os.getenv("PINECONE_API_KEY")

    # Initialize once
    model = init_model()
    index = init_pinecone(pinecone_key, INDEX_NAME)
    client = init_llm(openai_key)

    # Input queries
    queries = [
        "What is espresso coffee?",
        "How is latte made?",
        "What are coffee beans?",
        "Difference between espresso and cappuccino?",
        "Why is coffee popular?"
    ]

    # Run pipeline
    results = run_batch_rag(queries, model, index, client)

    # Print results
    for i, res in enumerate(results, 1):
        print(f"\n{'=' * 50}")
        print(f"Query {i}: {res['query']}")
        print(f"Answer : {res['answer']}")


# -------------------------------
# Entry Point
# -------------------------------
if __name__ == "__main__":
    load_dotenv()
    main()