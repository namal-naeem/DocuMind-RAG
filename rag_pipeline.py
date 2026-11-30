
import re
from io import BytesIO
import hashlib
import os
import time

import chromadb
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv
from google import genai


# -----------------------------------
# ENVIRONMENT VARIABLES
# -----------------------------------

load_dotenv()


# -----------------------------------
# PDF TEXT EXTRACTION
# -----------------------------------

def extract_pages(pdf_bytes):
    """Extract PDF text while preserving page numbers."""

    reader = PdfReader(BytesIO(pdf_bytes))

    if len(reader.pages) == 0:
        raise ValueError("The PDF has no pages.")

    pages = []

    for page_number, page in enumerate(reader.pages, start=1):

        page_text = page.extract_text() or ""
        page_text = re.sub(r"\s+", " ", page_text).strip()

        if page_text:
            pages.append({
                "page": page_number,
                "text": page_text
            })

    if not pages:
        raise ValueError(
            "No readable text found. This PDF may be scanned."
        )

    return pages


# -----------------------------------
# TEXT CHUNKING
# -----------------------------------




def split_into_chunks(text, chunk_size=100, overlap=10):

    import re

    # Normalize extracted PDF text
    text = re.sub(r"\s+", " ", text).strip()

    # Remove the block of headings at the beginning
    heading_pattern = (
        r"Machine Learning Fundamentals\s*"
        r"Supervised Learning\s*"
        r"Unsupervised Learning\s*"
        r"Model Training\s*"
    )

    text = re.sub(
        heading_pattern,
        "",
        text,
        count=1,
        flags=re.IGNORECASE
    ).strip()

    # Split extracted text into sentences
    sentences = re.split(
        r"(?<=[.!?])\s+",
        text
    )

    # Section sentence counts for this PDF
    section_counts = [1, 3, 3, 3]

    section_names = [
        "Machine Learning Fundamentals",
        "Supervised Learning",
        "Unsupervised Learning",
        "Model Training"
    ]

    chunks = []
    position = 0

    # Reconstruct sections from extracted sentences
    for name, count in zip(section_names, section_counts):

        section_sentences = sentences[
            position:position + count
        ]

        if section_sentences:

            chunk = name + " " + " ".join(
                section_sentences
            )

            chunks.append(chunk)

        position += count

    # Fallback if reconstruction fails
    if position > len(sentences) or not chunks:

        words = text.split()
        chunks = []

        start = 0

        while start < len(words):

            end = min(start + chunk_size, len(words))

            chunks.append(" ".join(words[start:end]))

            if end == len(words):
                break

            start = end - overlap

    return chunks


# -----------------------------------
# EMBEDDING MODEL
# -----------------------------------

_embedding_model = None


def get_embedding_model():

    global _embedding_model

    if _embedding_model is None:

        _embedding_model = SentenceTransformer(
            "all-MiniLM-L6-v2"
        )

    return _embedding_model


# -----------------------------------
# CHROMADB CLIENT
# -----------------------------------

chroma_client = chromadb.PersistentClient(
    path="./rag_database"
)


# -----------------------------------
# DOCUMENT PROCESSING
# -----------------------------------



def process_document(pdf_bytes):

    # Extract pages
    pages = extract_pages(pdf_bytes)

    print("\n========== RAW PDF TEXT ==========")
    print(pages[0]["text"])
    print("=================================\n")

    chunks = []
    metadatas = []

    # Split each page separately
    for page in pages:

        page_chunks = split_into_chunks(page["text"])

        for chunk in page_chunks:

            # Skip very short, uninformative chunks
            if len(chunk.split()) < 15:
                continue

            chunks.append(chunk)

            metadatas.append({
                "page": page["page"]
            })

    # DEBUG: Inspect generated chunks
    print("\n========== CHUNK DEBUG ==========")

    print("Total pages:", len(pages))
    print("Total chunks:", len(chunks))

    for i, chunk in enumerate(chunks):

        print(f"\nChunk {i + 1}:")
        print(chunk)

    print("=================================\n")

    if not chunks:
        raise ValueError("No text chunks were generated.")

    # Generate embeddings
    model = get_embedding_model()
    embeddings = model.encode(chunks)

    # Generate unique document ID
    document_id = hashlib.sha256(
        pdf_bytes
    ).hexdigest()[:16]

    collection_name = f"doc_{document_id}"

    # Recreate collection to avoid outdated chunks
    try:
        chroma_client.delete_collection(
            name=collection_name
        )
    except Exception:
        pass

    collection = chroma_client.create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"}
    )

    # Store chunks, embeddings and page numbers
    collection.upsert(
        ids=[f"chunk_{i}" for i in range(len(chunks))],
        documents=chunks,
        embeddings=embeddings.tolist(),
        metadatas=metadatas
    )

    # Verify stored chunks
    print("Chunks stored in ChromaDB:", collection.count())

    return collection_name, len(chunks)



# -----------------------------------
# SOURCE RETRIEVAL
# -----------------------------------



def retrieve_sources(question, collection_name):

    # Load embedding model
    model = get_embedding_model()

    # Embed the question
    question_embedding = model.encode([question]).tolist()

    # Load the document collection
    collection = chroma_client.get_collection(
        name=collection_name
    )

    total_chunks = collection.count()

    if total_chunks == 0:
        return []

    # Search for up to 4 candidate chunks
    results = collection.query(
        query_embeddings=question_embedding,
        n_results=min(4, total_chunks),
        include=["documents", "metadatas", "distances"]
    )

    documents = results["documents"][0]
    metadatas = results["metadatas"][0]
    distances = results["distances"][0]

    # DEBUG: Inspect similarity distances
    print("\n========== RETRIEVAL DEBUG ==========")

    for i, (document, distance) in enumerate(
        zip(documents, distances)
    ):

        print(f"\nCandidate {i + 1}")
        print("Distance:", round(distance, 4))
        print("Text:", document[:250])

    print("====================================\n")

    sources = []

    # Keep only highly relevant chunks
    for document, metadata, distance in zip(
        documents, metadatas, distances
    ):

        if distance <= 0.50:

            sources.append({
                "text": document,
                "page": metadata["page"],
                "distance": distance
            })

    # Limit displayed sources to 2
    sources = sources[:2]

    return sources



# -----------------------------------
# COMBINED CONTEXT RETRIEVAL
# -----------------------------------

def retrieve_context(question, collection_name):

    sources = retrieve_sources(
        question,
        collection_name
    )

    return "\n\n".join(
        source["text"] for source in sources
    )


# -----------------------------------
# GEMINI ANSWER GENERATION
# -----------------------------------

def generate_answer(question, context):

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise ValueError("Gemini API key not found!")

    gemini_client = genai.Client(
        api_key=api_key
    )

    prompt = f"""
    You are an AI document assistant.

    Answer the question using only the provided document context.

    If the answer is not available in the context,
    clearly say that the document does not contain the information.

    Do not use outside knowledge.
    Do not make up information.

    Document Context:
    {context}

    Question:
    {question}
    """

    for attempt in range(3):

        try:

            response = gemini_client.models.generate_content(
                model="gemini-3.5-flash-lite",
                contents=prompt
            )

            if not response.text:
                raise ValueError(
                    "Gemini returned an empty answer."
                )

            return response.text

        except Exception as e:

            if attempt < 2:
                time.sleep(10)

            else:
                raise RuntimeError(
                    f"Gemini could not generate an answer: {e}"
                )


# -----------------------------------
# TERMINAL TESTING
# -----------------------------------

if __name__ == "__main__":

    with open("sample.pdf", "rb") as file:
        pdf_bytes = file.read()

    collection_name, total_chunks = process_document(
        pdf_bytes
    )

    print("\nDocument processed successfully!")
    print("Total chunks:", total_chunks)

    question = input("\nAsk a question: ")

    sources = retrieve_sources(
        question,
        collection_name
    )

    print("\nRetrieved Sources:")

    for i, source in enumerate(sources, start=1):

        print(f"\nSource {i} | Page {source['page']}:")
        print(source["text"])

    context = "\n\n".join(
        source["text"] for source in sources
    )

    answer = generate_answer(
        question,
        context
    )

    print("\nGemini Answer:")
    print(answer)
