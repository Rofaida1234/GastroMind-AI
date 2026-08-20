"""
Gastro-AI Diagnostic Script
Tests every step of the RAG pipeline to find the problem.
"""
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
CHROMA_DIR = BASE_DIR / "data" / "chroma_db"

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")

print("=" * 60)
print("  GASTRO-AI DIAGNOSTIC TOOL")
print("=" * 60)

# ─── Step 1: Check .env and API key ─────────────────────────
print("\n[STEP 1] Checking GROQ_API_KEY...")
if not GROQ_API_KEY:
    print("  ❌ GROQ_API_KEY is EMPTY! Check your .env file.")
    sys.exit(1)
else:
    print(f"  ✅ GROQ_API_KEY found (starts with: {GROQ_API_KEY[:8]}...)")
    print(f"  ✅ GROQ_MODEL = {GROQ_MODEL}")

# ─── Step 2: Check ChromaDB ─────────────────────────────────
print("\n[STEP 2] Loading ChromaDB...")
try:
    from langchain_huggingface import HuggingFaceEmbeddings
    from langchain_community.vectorstores import Chroma

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    vectorstore = Chroma(
        persist_directory=str(CHROMA_DIR),
        embedding_function=embeddings,
    )
    collection = vectorstore._collection
    count = collection.count()
    print(f"  ✅ ChromaDB loaded. Total chunks: {count}")

    if count == 0:
        print("  ❌ ChromaDB is EMPTY! Run: python vectorstore.py")
        sys.exit(1)
except Exception as e:
    print(f"  ❌ Failed to load ChromaDB: {e}")
    sys.exit(1)

# ─── Step 3: Test similarity search ─────────────────────────
print("\n[STEP 3] Testing similarity search for 'GERD'...")
try:
    results = vectorstore.similarity_search("What is GERD?", k=3)
    print(f"  ✅ Retrieved {len(results)} chunks")

    if len(results) == 0:
        print("  ❌ No chunks returned! The vectorstore might be corrupted.")
        print("  💡 Try: delete data/chroma_db and re-run python vectorstore.py")
        sys.exit(1)

    for i, doc in enumerate(results):
        preview = doc.page_content[:200].replace('\n', ' ')
        print(f"\n  --- Chunk {i+1} ---")
        print(f"  {preview}...")
except Exception as e:
    print(f"  ❌ Similarity search failed: {e}")
    sys.exit(1)

# ─── Step 4: Test Groq API connection ───────────────────────
print("\n\n[STEP 4] Testing Groq API connection...")
try:
    from groq import Groq
    client = Groq(api_key=GROQ_API_KEY, timeout=30)

    # Simple test - just say hello
    test_response = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[{"role": "user", "content": "Say hello in one word."}],
        max_tokens=10,
        temperature=0.0,
    )
    test_answer = test_response.choices[0].message.content.strip()
    print(f"  ✅ Groq API works! Test response: '{test_answer}'")
except Exception as e:
    print(f"  ❌ Groq API failed: {e}")
    sys.exit(1)

# ─── Step 5: Test FULL RAG pipeline ─────────────────────────
print("\n[STEP 5] Testing full RAG pipeline (question: 'What is GERD?')...")
try:
    question = "What is GERD?"
    results = vectorstore.similarity_search(question, k=5)
    context = "\n\n".join(doc.page_content for doc in results)
    context = context[:6000]

    print(f"  📄 Context length: {len(context)} chars")

    SYSTEM_PROMPT = (
        "You are Gastro-AI, an expert medical assistant specialized in gastrointestinal health. "
        "Use ONLY the provided context from trusted medical documents to answer the question. "
        "Do NOT invent any medical facts. "
        "If the answer is not contained within the context, state clearly: "
        "'المعلومة غير متوفرة في الوثائق الطبية المرفقة.' "
        "Always reply in the same language as the user's question "
        "(Arabic if asked in Arabic, English if asked in English). "
        "Format your response clearly with bullet points or paragraphs if appropriate."
    )

    user_message = (
        f"The following are excerpts from trusted medical documents. "
        f"Use them to answer the question below.\n\n"
        f"--- START OF MEDICAL DOCUMENTS ---\n"
        f"{context}\n"
        f"--- END OF MEDICAL DOCUMENTS ---\n\n"
        f"Question: {question}"
    )

    print(f"\n  📝 Full user message being sent (first 500 chars):")
    print(f"  {user_message[:500]}...")

    response = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
        max_tokens=1024,
        temperature=0.0,
    )

    answer = response.choices[0].message.content.strip()
    print(f"\n  🤖 MODEL ANSWER:")
    print(f"  {answer[:500]}")

    if "غير متوفرة" in answer:
        print("\n  ⚠️  Model still says info not available!")
        print("  💡 This means the MODEL is the problem, not the retrieval.")
        print("  💡 The context IS being sent but the model ignores it.")
        print("  💡 Let's try WITHOUT the Arabic refusal instruction...")

        # Try with a simpler system prompt
        SIMPLE_PROMPT = (
            "You are a helpful medical assistant. Answer the user's question "
            "based ONLY on the provided medical document excerpts. "
            "Reply in the same language as the question."
        )

        response2 = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[
                {"role": "system", "content": SIMPLE_PROMPT},
                {"role": "user", "content": user_message},
            ],
            max_tokens=1024,
            temperature=0.0,
        )
        answer2 = response2.choices[0].message.content.strip()
        print(f"\n  🤖 ANSWER WITH SIMPLIFIED PROMPT:")
        print(f"  {answer2[:500]}")
    else:
        print("\n  ✅ Model answered correctly!")

except Exception as e:
    print(f"  ❌ RAG pipeline failed: {e}")
    import traceback
    traceback.print_exc()

print("\n" + "=" * 60)
print("  DIAGNOSTIC COMPLETE")
print("=" * 60)
