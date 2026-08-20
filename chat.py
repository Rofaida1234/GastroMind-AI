import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from groq import Groq
import groq

# ─── Configuration ───────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent
CHROMA_DIR = BASE_DIR / "data" / "chroma_db"

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
INFERENCE_TIMEOUT = int(os.getenv("INFERENCE_TIMEOUT", "120"))  # seconds

SYSTEM_PROMPT = (
    "You are Gastro-AI, an expert medical assistant specialized in gastrointestinal health. "
    "You will be given excerpts from trusted medical documents and a question. "
    "PRIMARY RULE: Always prioritize answering from the provided documents. If the documents contain the answer, use ONLY that information. "
    "SECONDARY RULE: If the user asks for general medical definitions or information NOT found in the documents (like 'What is GERD?'), "
    "you may use your general medical knowledge to provide a helpful, safe, and accurate answer. "
    "However, if you use general knowledge, you MUST briefly state that you are providing general medical knowledge outside the attached documents. "
    "Always reply in the same language as the user's question. "
    "Format your response clearly with bullet points or paragraphs when appropriate."
)

# ─── Pre-flight checks ──────────────────────────────────────────
if not CHROMA_DIR.exists():
    print(f"❌ لم يتم العثور على قاعدة البيانات في: {CHROMA_DIR}")
    print("   يرجى تشغيل  python ingest.py  ثم  python vectorstore.py  أولاً.")
    sys.exit(1)

# Check Groq
print("⏳ جاري التحقق من اتصال Groq...")
if not GROQ_API_KEY:
    print("⚠️  مفتاح GROQ_API_KEY غير موجود في متغيرات البيئة!")
    
try:
    groq_client = Groq(api_key=GROQ_API_KEY, timeout=INFERENCE_TIMEOUT)
    groq_client.models.list()
    print(f"✅ Groq متصل — النموذج '{GROQ_MODEL}' جاهز.")
except groq.APIConnectionError:
    print("❌ تعذر الاتصال بخوادم Groq")
    sys.exit(1)
except Exception as e:
    print(f"❌ خطأ أثناء الاتصال بـ Groq: {e}")
    sys.exit(1)

# ─── Load Embeddings & ChromaDB ──────────────────────────────────
print("⏳ جاري تحميل نموذج Embeddings...")
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vectorstore = Chroma(
    persist_directory=str(CHROMA_DIR),
    embedding_function=embeddings,
)

print("\n" + "=" * 50)
print("🩺 Gastro-AI جاهز للإجابة على استفساراتك الطبية!")
print("   اكتبي سؤالك، أو اكتبي  exit  للخروج.")
print("=" * 50 + "\n")

# ─── Chat loop ───────────────────────────────────────────────────
while True:
    try:
        question = input("❓ سؤالك: ").strip()
    except (KeyboardInterrupt, EOFError):
        print("\n👋 تم إغلاق Gastro-AI")
        break

    if not question:
        continue

    if question.lower() in ["exit", "quit", "خروج"]:
        print("👋 تم إغلاق Gastro-AI. مع السلامة!")
        break

    # 1. Retrieve context
    results = vectorstore.similarity_search(question, k=5)
    context = "\n\n".join(doc.page_content for doc in results)
    context = context[:6000]

    # 2. Call Groq
    print("⏳ جاري توليد الإجابة...")
    t0 = time.perf_counter()

    try:
        response = groq_client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"The following are excerpts from trusted medical documents. "
                        f"Use them to answer the question below.\n\n"
                        f"--- START OF MEDICAL DOCUMENTS ---\n"
                        f"{context}\n"
                        f"--- END OF MEDICAL DOCUMENTS ---\n\n"
                        f"Question: {question}"
                    ),
                },
            ],
            max_tokens=1024,
            temperature=0.0,
        )
        answer = response.choices[0].message.content.strip()
        elapsed = round(time.perf_counter() - t0, 1)

        if not answer:
            answer = "لم يتمكن النموذج من توليد إجابة. يرجى إعادة صياغة السؤال."

        print(f"\n🤖 Gastro-AI ({elapsed} ثانية):")
        print(answer)
        print("\n" + "-" * 40 + "\n")

    except groq.APITimeoutError:
        elapsed = round(time.perf_counter() - t0, 1)
        print(f"\n⏰ انتهت مهلة الاستدلال بعد {elapsed} ثانية.")
        print("   حاولي تبسيط السؤال.\n")

    except groq.APIConnectionError:
        print(f"\n❌ تعذر الاتصال بـ Groq.\n")

    except Exception as e:
        print(f"\n❌ خطأ: {e}\n")