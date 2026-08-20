"""Test: Is the system prompt causing gpt-oss-20b to refuse?"""
import os
from dotenv import load_dotenv
load_dotenv()
from groq import Groq

client = Groq(api_key=os.getenv("GROQ_API_KEY"), timeout=60)
MODEL = "openai/gpt-oss-20b"

context = """Discussion
Our research demonstrated a significant association between COVID-19 and heightened risks of GI dysfunction, 
GERD, and other digestive system ailments in the long term. The risks of GI dysfunction, PUD, GERD, and 
NAFLD were evident even in non-hospitalized COVID-19 patients. In addition, the risks of GI dysfunction and 
GERD did not decrease after 1-year follow-up.

Results Compared with the contemporary comparison group, patients with previous COVID-19 infection had 
higher risks of digestive diseases, including gastrointestinal (GI) dysfunction (HR 1.38 (95% CI 1.26 to 1.51)); peptic 
ulcer disease (HR 1.23 (1.00 to 1.52)); gastroesophageal reflux disease (GERD) (HR 1.41 (1.30 to 1.53)); gallbladder 
disease (HR 1.21 (1.06 to 1.38)); severe liver disease (HR 1.35 (1.03 to 1.76))."""

question = "What is GERD?"

# Test 1: Current system prompt (with Arabic refusal instruction)
print("=" * 60)
print("TEST 1: Current system prompt (with Arabic refusal)")
print("=" * 60)
sys1 = (
    "You are Gastro-AI, an expert medical assistant specialized in gastrointestinal health. "
    "Use ONLY the provided context from trusted medical documents to answer the question. "
    "Do NOT invent any medical facts. "
    "If the answer is not contained within the context, state clearly: "
    "'المعلومة غير متوفرة في الوثائق الطبية المرفقة.' "
    "Always reply in the same language as the user's question "
    "(Arabic if asked in Arabic, English if asked in English). "
    "Format your response clearly with bullet points or paragraphs if appropriate."
)
r1 = client.chat.completions.create(
    model=MODEL,
    messages=[
        {"role": "system", "content": sys1},
        {"role": "user", "content": f"--- DOCUMENTS ---\n{context}\n--- END ---\n\nQuestion: {question}"},
    ],
    max_tokens=512, temperature=0.0,
)
print(f"Answer: {r1.choices[0].message.content}\n")


# Test 2: Simple English system prompt
print("=" * 60)
print("TEST 2: Simple English system prompt (no Arabic)")
print("=" * 60)
sys2 = (
    "You are a medical assistant. Answer questions using ONLY the provided documents. "
    "If the answer is not in the documents, say 'Information not found in documents.'"
)
r2 = client.chat.completions.create(
    model=MODEL,
    messages=[
        {"role": "system", "content": sys2},
        {"role": "user", "content": f"Documents:\n{context}\n\nQuestion: {question}"},
    ],
    max_tokens=512, temperature=0.0,
)
print(f"Answer: {r2.choices[0].message.content}\n")


# Test 3: No system prompt at all
print("=" * 60)
print("TEST 3: No system prompt, context in user message only")
print("=" * 60)
r3 = client.chat.completions.create(
    model=MODEL,
    messages=[
        {"role": "user", "content": f"Based on these documents, answer: {question}\n\nDocuments:\n{context}"},
    ],
    max_tokens=512, temperature=0.0,
)
print(f"Answer: {r3.choices[0].message.content}\n")


# Test 4: Try with a bigger model
print("=" * 60)
print("TEST 4: Same prompt but with openai/gpt-oss-120b")
print("=" * 60)
r4 = client.chat.completions.create(
    model="openai/gpt-oss-120b",
    messages=[
        {"role": "system", "content": sys1},
        {"role": "user", "content": f"--- DOCUMENTS ---\n{context}\n--- END ---\n\nQuestion: {question}"},
    ],
    max_tokens=512, temperature=0.0,
)
print(f"Answer: {r4.choices[0].message.content}\n")
