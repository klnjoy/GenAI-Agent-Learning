from sentence_transformers import SentenceTransformer
from pinecone import Pinecone
import uuid
import os
from dotenv import load_dotenv


# -------------------------------
# 1. Initialize Model & Pinecone
# -------------------------------
def init_model():
    return SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')


def init_pinecone(api_key, index_name):
    pc = Pinecone(api_key=api_key)
    return pc.Index(index_name)


# -------------------------------
# 2. Ingestion Function
# -------------------------------
def ingest_data(index, model, content, namespace="__default__"):
    if not content:
        print("No data to ingest")
        return

    # Unique IDs (avoid overwrite)
    ids = [str(uuid.uuid4()) for _ in content]

    # Embeddings
    embeddings = model.encode(content).tolist()

    # Metadata
    metadata = [{"text": text} for text in content]

    # Combine
    vectors = list(zip(ids, embeddings, metadata))

    # Upsert
    index.upsert(
        vectors=vectors,
        namespace=namespace
    )

    print(f" Ingested {len(content)} records successfully!")


# -------------------------------
# 3. Main Method
# -------------------------------
def main():
    # 🔐 Replace with your keys
    load_dotenv()
    PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
    INDEX_NAME = "working-with-pinecone"
    hf_token_key =os.getenv("HF_TOKEN")
    # Initialize
    model = init_model()
    index = init_pinecone(PINECONE_API_KEY, INDEX_NAME)

    # Content Data
    content = [
        "Coffee is a popular beverage made from roasted beans.",
        "Tea contains antioxidants and improves health.",
        "Laptop computers are used for programming and work.",
        "Vector databases store embeddings for similarity search.",
        "Neural networks are used in deep learning models.",
        "Espresso is a strong form of coffee.",
        "Green tea is known for its health benefits.",
        "Machine learning models require training and inference.",
        "Pinecone is used for storing vector embeddings.",
        "Cappuccino contains coffee, milk, and foam.",
        "Transformers are used in modern AI systems.",
        "Databases store structured and unstructured data.",
        "Black tea has caffeine and strong flavor.",
        "Embeddings convert text into numerical vectors.",
        "AI models use GPUs for faster computation.",
        "Latte is made with espresso and milk.",
        "Semantic search finds meaning in text.",
        "Coffee beans are grown in tropical regions.",
        "Vector similarity uses cosine similarity.",
        "AI helps automate many tasks."
    ]

    # Ingest Data
    ingest_data(index, model, content)


# -------------------------------
# Entry Point
# -------------------------------
if __name__ == "__main__":
    main()