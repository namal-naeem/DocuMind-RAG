from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import chromadb
import os
from dotenv import load_dotenv
from google import genai

# Load API key from .env file
load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("Gemini API key not found!")

# Connect to Gemini
gemini_client = genai.Client(api_key=api_key)
# Load PDF document
reader = PdfReader("sample.pdf")

# Extract text
text = ""

for page in reader.pages:
    text += page.extract_text() or ""

# Display extracted text
print(text)

# Clean extracted text
import re

text = re.sub(r"\s+", " ", text).strip()

# Split text into word-based chunks
chunk_size = 60
overlap = 10

words = text.split()
chunks = []

start = 0

while start < len(words):
    end = min(start + chunk_size, len(words))

    chunk = " ".join(words[start:end])

    chunks.append(chunk)

    if end == len(words):
        break

    start = end - overlap

print("\nTotal chunks:", len(chunks))

for i, chunk in enumerate(chunks):
    print(f"\nChunk {i + 1}:")
    print(chunk)

# Display chunks
print("\nTotal chunks:", len(chunks))

for i, chunk in enumerate(chunks):
    print(f"\nChunk {i + 1}:")
    print(chunk)

# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Convert chunks into embeddings
embeddings = model.encode(chunks)

print("\nEmbeddings shape:", embeddings.shape)


# Create ChromaDB client
client = chromadb.PersistentClient(path="./rag_database")

# Create a collection
collection = client.get_or_create_collection(
    name="document_collection_v2",
    metadata={"hnsw:space": "cosine"}
)

# Store chunks and embeddings
collection.upsert(
    ids=[f"chunk_{i}" for i in range(len(chunks))],
    documents=chunks,
    embeddings=embeddings.tolist()
)

print("\nTotal stored chunks:", collection.count())


# Ask a question
question = input("\nAsk a question about your document: ")

# Convert question into embedding
question_embedding = model.encode([question])

# Search ChromaDB
results = collection.query(
    query_embeddings=question_embedding.tolist(),
    n_results=2
)

# Display retrieved chunks
print("\nRetrieved Information:")

for i, document in enumerate(results["documents"][0]):
    print(f"\nResult {i + 1}:")
    print(document)

# Combine retrieved chunks into context
context = "\n\n".join(results["documents"][0])

# Create prompt for Gemini
prompt = f"""
You are an AI assistant answering questions about a document.

Answer the question using only the information provided below.
If the answer is not available in the document, say so.

Document Context:
{context}

Question:
{question}
"""

# Generate answer using Gemini
import time

# Generate answer using Gemini
for attempt in range(3):
    try:
        response = gemini_client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=prompt
)
        

        print("\nGemini's Answer:")
        print(response.text)
        break

    except Exception as e:
        print(f"\nAttempt {attempt + 1} failed: {e}")

        if attempt < 2:
            print("Retrying in 10 seconds...")
            time.sleep(10)
        else:
            print("Gemini is currently unavailable. Try again later.")

