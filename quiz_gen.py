"""
Project 2: RAG Quiz Generator (Structured Output & Hosted Vector DB)
====================================================================

A CLI tool to parse, chunk, embed, and upload a document to Qdrant Cloud,
then retrieve topic-specific context to generate validated multiple-choice
questions using Gemini 2.5 Flash, Pydantic, and corrective retries.
"""

import argparse
import json
import os
import re
import sys
import textwrap
import time
from typing import List, Dict, Any, Optional

from dotenv import load_dotenv
from google import genai
from pydantic import BaseModel, Field, ValidationError
from pypdf import PdfReader
from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels
from sentence_transformers import SentenceTransformer

# ─────────────────────────────────────────────────────────────────────────────
# Configuration & Constants
# ─────────────────────────────────────────────────────────────────────────────
CHUNK_SIZE = 400      # words per chunk
CHUNK_OVERLAP = 50    # overlap in words
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
DEFAULT_COLLECTION = "quiz_gen"
GEMINI_MODEL = "gemini-2.5-flash"

# ─────────────────────────────────────────────────────────────────────────────
# Pydantic Schema for MCQ Validation
# ─────────────────────────────────────────────────────────────────────────────
class MCQQuestion(BaseModel):
    question: str = Field(..., description="The multiple choice question text based strictly on the context.")
    options: List[str] = Field(
        ..., 
        min_length=4, 
        max_length=4, 
        description="List of exactly 4 options. Only one option must be correct."
    )
    correct_index: int = Field(
        ..., 
        ge=0, 
        le=3, 
        description="The 0-based index of the correct option in the options list (0, 1, 2, or 3)."
    )
    explanation: str = Field(
        ..., 
        description="Explanation of why the correct option is correct, referencing the context."
    )

# ─────────────────────────────────────────────────────────────────────────────
# 1. PARSE — Extract text page by page
# ─────────────────────────────────────────────────────────────────────────────
def parse_pdf(pdf_path: str) -> List[Dict[str, Any]]:
    """
    Reads a PDF and returns a list of page dicts.
    """
    print(f"\n[1/5] Parsing PDF: {pdf_path}")
    reader = PdfReader(pdf_path)
    pages = []

    for i, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        # Normalize whitespace but preserve paragraph breaks
        text = " ".join(text.split())
        if text.strip():
            pages.append({"page_number": i, "text": text})

    print(f"      → Extracted {len(pages)} pages with text")
    return pages

# ─────────────────────────────────────────────────────────────────────────────
# 2. CHUNK — Split page text into overlapping chunks
# ─────────────────────────────────────────────────────────────────────────────
def chunk_pages(pages: List[Dict[str, Any]], chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[Dict[str, Any]]:
    """
    Splits page text into word-level overlapping chunks.
    """
    print(f"\n[2/5] Chunking text (size={chunk_size} words, overlap={overlap} words)")
    chunks = []

    for page in pages:
        words = page["text"].split()
        page_num = page["page_number"]
        start = 0
        chunk_idx = 0

        while start < len(words):
            end = start + chunk_size
            chunk_words = words[start:end]
            chunk_text = " ".join(chunk_words)

            chunks.append({
                "id": f"p{page_num}_c{chunk_idx}",
                "text": chunk_text,
                "page_number": page_num,
                "chunk_index": chunk_idx,
            })

            chunk_idx += 1
            # Advance by (chunk_size - overlap) so the next chunk overlaps
            start += chunk_size - overlap
            if start >= len(words):
                break

    print(f"      → Created {len(chunks)} chunks across {len(pages)} pages")
    return chunks

# ─────────────────────────────────────────────────────────────────────────────
# 3. EMBED + STORE — Vectorize and upload to Qdrant Cloud
# ─────────────────────────────────────────────────────────────────────────────
def embed_and_store_qdrant(
    chunks: List[Dict[str, Any]], 
    qdrant_url: str, 
    qdrant_key: str, 
    collection_name: str
) -> QdrantClient:
    """
    Vectorizes chunks locally and uploads them to Qdrant Cloud.
    """
    print(f"\n[3/5] Loading embedding model: {EMBEDDING_MODEL}")
    embedder = SentenceTransformer(EMBEDDING_MODEL)

    print(f"      Connecting to Qdrant Cloud at {qdrant_url}")
    client = QdrantClient(url=qdrant_url, api_key=qdrant_key, timeout=60)

    # Recreate the collection for a clean slate
    print(f"      Re-creating collection: '{collection_name}'")
    if client.collection_exists(collection_name):
        client.delete_collection(collection_name)
    
    client.create_collection(
        collection_name=collection_name,
        vectors_config=qmodels.VectorParams(
            size=384,  # all-MiniLM-L6-v2 dimension
            distance=qmodels.Distance.COSINE
        )
    )

    print(f"      Embedding {len(chunks)} chunks... (this may take a moment)")
    texts = [c["text"] for c in chunks]
    embeddings = embedder.encode(texts, show_progress_bar=True)
    
    if not isinstance(embeddings, list):
        embeddings = embeddings.tolist()

    print("      Uploading vectors to Qdrant Cloud...")
    points = []
    for i, chunk in enumerate(chunks):
        points.append(
            qmodels.PointStruct(
                id=i,  # Simple integer ID
                vector=embeddings[i],
                payload={
                    "chunk_id": chunk["id"],
                    "text": chunk["text"],
                    "page_number": chunk["page_number"],
                    "chunk_index": chunk["chunk_index"]
                }
            )
        )

    # Upsert in batches of 100
    batch_size = 100
    for start_idx in range(0, len(points), batch_size):
        end_idx = min(start_idx + batch_size, len(points))
        client.upsert(
            collection_name=collection_name,
            points=points[start_idx:end_idx]
        )

    print(f"      → Successfully stored {len(chunks)} vectors in Qdrant Cloud collection '{collection_name}'")
    return client

# ─────────────────────────────────────────────────────────────────────────────
# 4. RETRIEVE — Query Qdrant Cloud
# ─────────────────────────────────────────────────────────────────────────────
def retrieve_qdrant(
    topic: str, 
    client: QdrantClient, 
    collection_name: str, 
    top_k: int = 4
) -> List[Dict[str, Any]]:
    """
    Embeds the topic query and retrieves the top_k most similar chunks.
    """
    embedder = SentenceTransformer(EMBEDDING_MODEL)
    query_vector = embedder.encode([topic])[0].tolist()

    print(f"\n[Retrieval] Querying Qdrant Cloud for topic: '{topic}'")
    # client.search() was removed in qdrant-client >= 1.16 — use query_points() instead
    response = client.query_points(
        collection_name=collection_name,
        query=query_vector,
        limit=top_k,
        with_payload=True,
    )

    hits = []
    for result in response.points:
        hits.append({
            "text": result.payload["text"],
            "page_number": result.payload["page_number"],
            "score": result.score
        })
    
    print(f"      → Retrieved {len(hits)} matching chunks")
    return hits

# ─────────────────────────────────────────────────────────────────────────────
# 5. GENERATE + VALIDATE + RETRY — Structured Generation
# ─────────────────────────────────────────────────────────────────────────────
def clean_and_parse_json(raw_text: str) -> Dict[str, Any]:
    """
    Cleans up markdown code blocks if the LLM wrapped its response in them,
    then parses as JSON.
    """
    cleaned = raw_text.strip()
    # Strip markdown formatting block if present
    if cleaned.startswith("```"):
        match = re.match(r"^```(?:json)?\s*(.*?)\s*```$", cleaned, re.DOTALL)
        if match:
            cleaned = match.group(1).strip()
    return json.loads(cleaned)

def generate_mcq(
    topic: str, 
    retrieved_chunks: List[Dict[str, Any]], 
    gemini_client: genai.Client
) -> Optional[MCQQuestion]:
    """
    Generates a single multiple-choice question using retrieved context.
    Uses validation and a corrective retry loop on validation failure.
    """
    context_parts = []
    for i, chunk in enumerate(retrieved_chunks, start=1):
        context_parts.append(f"[Chunk {i} — Page {chunk['page_number']}]\n{chunk['text']}")
    context_text = "\n\n".join(context_parts)

    # Initial instruction prompt requesting raw JSON
    base_prompt = textwrap.dedent(f"""
        You are an expert educator. Your task is to generate exactly ONE multiple-choice question (MCQ) based strictly on the provided context excerpts about the topic: "{topic}".
        
        RULES:
        1. The question and options must be based solely on the provided document excerpts.
        2. Do not use any external knowledge.
        3. Generate exactly 4 options.
        4. Provide a clear explanation of why the correct option is correct, referencing the context.
        5. Output your response as a single, raw JSON object matching the schema below.
        6. Do NOT wrap the JSON output in markdown code blocks (e.g. do not use ```json ... ```).
        7. Do NOT include any introductory or explanatory text outside the JSON. Return only the JSON object.

        JSON SCHEMA:
        {{
            "question": "The question text",
            "options": [
                "Option A",
                "Option B",
                "Option C",
                "Option D"
            ],
            "correct_index": 0, // 0-based index of the correct option (0, 1, 2, or 3)
            "explanation": "Why this option is correct based on the text"
        }}

        CONTEXT EXCERPTS:
        {context_text}
    """).strip()

    prompt = base_prompt
    max_attempts = 3

    for attempt in range(1, max_attempts + 1):
        print(f"\n[Generation] Requesting MCQ for topic '{topic}' (Attempt {attempt}/{max_attempts})...")
        try:
            response = gemini_client.models.generate_content(
                model=GEMINI_MODEL,
                contents=prompt,
            )
            raw_text = response.text.strip()
            
            # Print raw response so user can examine failure modes
            print(f"\n--- [Raw LLM Response - Attempt {attempt}] ---")
            print(raw_text)
            print("------------------------------------------")

            # 1. Parse JSON
            try:
                data = clean_and_parse_json(raw_text)
            except Exception as e:
                raise ValueError(f"JSON Parsing failed. Expected a raw JSON object but got parsing error: {e}")

            # 2. Validate with Pydantic
            mcq = MCQQuestion(**data)
            print(f"✅ Success: MCQ generated successfully on attempt {attempt}!")
            return mcq

        except (ValueError, ValidationError) as e:
            error_message = str(e)
            print(f"❌ Validation Failed: {error_message}")
            
            if attempt == max_attempts:
                print(f"🚫 Maximum attempts reached. Skipping topic '{topic}'.")
                return None

            # Build corrective prompt for next attempt
            print("🔄 Constructing corrective prompt...")
            prompt = textwrap.dedent(f"""
                Your previous response failed validation and threw the following error:
                
                ERROR:
                {error_message}
                
                PREVIOUS RESPONSE:
                {raw_text}
                
                Please correct the response. Ensure you output ONLY a valid JSON object matching the schema below.
                Do NOT add markdown formatting, do NOT write ```json, and do NOT include any introductory/concluding text.
                
                JSON SCHEMA:
                {{
                    "question": "The question text",
                    "options": [
                        "Option A",
                        "Option B",
                        "Option C",
                        "Option D"
                    ],
                    "correct_index": 0,
                    "explanation": "Why this option is correct based on the text"
                }}

                CONTEXT EXCERPTS:
                {context_text}
            """).strip()

    return None

# ─────────────────────────────────────────────────────────────────────────────
# Main Execution Loop & CLI
# ─────────────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="RAG Quiz Generator: Generate validated MCQs from a document via Qdrant Cloud."
    )
    parser.add_argument(
        "--pdf",
        help="Path to the PDF file (required for ingestion)."
    )
    parser.add_argument(
        "--ingest",
        action="store_true",
        help="Ingest/re-index the PDF into Qdrant Cloud."
    )
    parser.add_argument(
        "--topics",
        nargs="+",
        help="One or more topics/queries to generate questions for."
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=4,
        help="Number of chunks to retrieve per topic (default: 4)."
    )
    parser.add_argument(
        "--output",
        default="quiz_output.json",
        help="Output JSON file for generated quiz questions (default: quiz_output.json)."
    )
    parser.add_argument(
        "--retrieve-only",
        help="Run retrieval only for a query and print matching chunks (no LLM generation)."
    )
    args = parser.parse_args()

    # Load environment
    load_dotenv()

    # Validate Credentials
    qdrant_url = os.getenv("QDRANT_URL")
    qdrant_key = os.getenv("QDRANT_API_KEY")
    collection_name = os.getenv("QDRANT_COLLECTION", DEFAULT_COLLECTION)
    gemini_key = os.getenv("GEMINI_API_KEY")

    if not qdrant_url or not qdrant_key:
        print("[ERROR] Qdrant credentials missing. Please set QDRANT_URL and QDRANT_API_KEY in your .env file.")
        sys.exit(1)

    if not gemini_key:
        print("[ERROR] GEMINI_API_KEY missing. Please set it in your .env file.")
        sys.exit(1)

    # Initialize Gemini client
    gemini_client = genai.Client(api_key=gemini_key)

    # 1. Handle Ingestion
    if args.ingest:
        if not args.pdf:
            print("[ERROR] --pdf <path> is required when --ingest is specified.")
            sys.exit(1)
        if not os.path.isfile(args.pdf):
            print(f"[ERROR] PDF file not found: {args.pdf}")
            sys.exit(1)

        pages = parse_pdf(args.pdf)
        chunks = chunk_pages(pages)
        embed_and_store_qdrant(chunks, qdrant_url, qdrant_key, collection_name)
        print("\n✅ Ingestion complete.")
        if not args.topics and not args.retrieve_only:
            sys.exit(0)

    # Re-initialize QdrantClient for retrieval/generation
    qdrant_client = QdrantClient(url=qdrant_url, api_key=qdrant_key, timeout=60)

    # Verify collection exists if we are going to query
    if args.retrieve_only or args.topics:
        if not qdrant_client.collection_exists(collection_name):
            print(f"[ERROR] Collection '{collection_name}' does not exist on Qdrant Cloud. Run with --ingest first.")
            sys.exit(1)

    # 2. Handle Retrieve-Only Checkpoint
    if args.retrieve_only:
        hits = retrieve_qdrant(args.retrieve_only, qdrant_client, collection_name, args.top_k)
        print(f"\n=== Retrieval Results for: '{args.retrieve_only}' ===")
        for i, h in enumerate(hits, start=1):
            print(f"\n[{i}] Page {h['page_number']} (Score: {h['score']:.4f})")
            print(f"    Text snippet: {h['text'][:200]}...")
        sys.exit(0)

    # 3. Handle Generation Mode
    if args.topics:
        quiz_set = []
        for topic in args.topics:
            hits = retrieve_qdrant(topic, qdrant_client, collection_name, args.top_k)
            if not hits:
                print(f"⚠️ No context retrieved for topic '{topic}'. Skipping.")
                continue

            mcq = generate_mcq(topic, hits, gemini_client)
            if mcq:
                quiz_set.append(mcq.model_dump())

        if quiz_set:
            with open(args.output, "w", encoding="utf-8") as f:
                json.dump(quiz_set, f, indent=2, ensure_ascii=False)
            print(f"\n🎉 Generated {len(quiz_set)} MCQs. Saved to '{args.output}'.")
        else:
            print("\n❌ No MCQs were successfully generated.")
    else:
        if not args.ingest:
            print("Please specify a mode. Run with --help for options.")

if __name__ == "__main__":
    main()
