import os
import time
import asyncio
import logging
from pathlib import Path
from contextlib import asynccontextmanager

from dotenv import load_dotenv
load_dotenv()

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from groq import AsyncGroq
import groq

# ─── Configuration ───────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent
CHROMA_DIR = BASE_DIR / "data" / "chroma_db"

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
INFERENCE_TIMEOUT = int(os.getenv("INFERENCE_TIMEOUT", "120"))  # seconds

# ─── Logging ─────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s │ %(levelname)-7s │ %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("gastro-ai")

# ─── Concurrency guard ──────────────────────────────────────────
# Only 1 inference at a time — protects limited GPU/CPU resources
inference_semaphore = asyncio.Semaphore(1)

# ─── Shared resources (populated on startup) ─────────────────────
vectorstore = None
groq_client = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load resources on startup, clean up on shutdown."""
    global vectorstore, groq_client

    # 1. Embeddings + ChromaDB
    log.info("⏳ Loading embeddings model...")
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    if not CHROMA_DIR.exists():
        log.warning(f"⚠️  ChromaDB directory not found: {CHROMA_DIR}")
        log.warning("   Run  python ingest.py && python vectorstore.py  first.")

    vectorstore = Chroma(
        persist_directory=str(CHROMA_DIR),
        embedding_function=embeddings,
    )
    log.info("✅ ChromaDB loaded.")

    # 2. Async Groq client
    if not GROQ_API_KEY:
        log.warning("⚠️  GROQ_API_KEY not found in environment!")
    
    groq_client = AsyncGroq(
        api_key=GROQ_API_KEY,
        timeout=INFERENCE_TIMEOUT,
    )
    log.info(f"✅ Groq client initialized — model '{GROQ_MODEL}' ready.")

    log.info("🩺 Gastro-AI API is ready!")
    yield

    # Shutdown
    await groq_client.close()
    log.info("👋 Gastro-AI API shut down.")


# ─── FastAPI App ─────────────────────────────────────────────────
app = FastAPI(
    title="Gastro-AI API",
    description="Medical RAG Assistant for Gastrointestinal Health",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─── Models ──────────────────────────────────────────────────────
class QuestionRequest(BaseModel):
    question: str


class AnswerResponse(BaseModel):
    question: str
    answer: str
    sources_count: int
    inference_time_seconds: float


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


# ─── Endpoints ───────────────────────────────────────────────────
@app.get("/")
async def home():
    return {
        "status": "online",
        "message": "🩺 Gastro-AI API is running!",
        "model": GROQ_MODEL,
        "provider": "Groq",
    }


@app.get("/health")
async def health():
    """Detailed health check — probes Groq and ChromaDB."""
    checks = {"groq": "unknown", "vectorstore": "unknown"}

    # Check Groq
    if GROQ_API_KEY:
        try:
            # simple ping to models endpoint
            await groq_client.models.list()
            checks["groq"] = "healthy"
        except Exception as e:
            checks["groq"] = f"unhealthy: {e}"
    else:
        checks["groq"] = "unhealthy: GROQ_API_KEY missing"

    # Check vectorstore
    try:
        count = vectorstore._collection.count()
        checks["vectorstore"] = f"healthy ({count} chunks)"
    except Exception as e:
        checks["vectorstore"] = f"unhealthy: {e}"

    all_healthy = all("healthy" in str(v) for v in checks.values())
    return {"status": "ok" if all_healthy else "degraded", "checks": checks}


@app.post("/ask", response_model=AnswerResponse)
async def ask_ai(data: QuestionRequest):
    question = data.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="السؤال لا يمكن أن يكون فارغاً.")

    # ── Guard: reject if another inference is already running ─────
    if inference_semaphore.locked():
        raise HTTPException(
            status_code=503,
            detail="الخادم مشغول بمعالجة سؤال آخر، يرجى الانتظار لحظات وإعادة المحاولة.",
        )

    async with inference_semaphore:
        t0 = time.perf_counter()

        try:
            # 1. Retrieve context from ChromaDB
            results = await asyncio.to_thread(
                vectorstore.similarity_search, question, k=5
            )
            context = "\n\n".join(doc.page_content for doc in results)
            context = context[:6000]

            log.info(f"📄 Retrieved {len(results)} chunks, context length: {len(context)} chars")
            if results:
                log.info(f"📄 First chunk preview: {results[0].page_content[:150]}...")

            # 2. Call Groq chat API
            log.info(f"📨 Sending question to Groq: {question[:80]}...")

            response = await groq_client.chat.completions.create(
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

            answer_text = response.choices[0].message.content.strip()

            if not answer_text:
                answer_text = "لم يتمكن النموذج من توليد إجابة. يرجى إعادة صياغة السؤال."

            elapsed = round(time.perf_counter() - t0, 2)
            log.info(f"✅ Answer generated in {elapsed}s")

            return AnswerResponse(
                question=question,
                answer=answer_text,
                sources_count=len(results),
                inference_time_seconds=elapsed,
            )

        except groq.APITimeoutError:
            elapsed = round(time.perf_counter() - t0, 2)
            log.error(f"⏰ Groq timeout after {elapsed}s")
            raise HTTPException(
                status_code=504,
                detail=f"انتهت مهلة الاستدلال ({INFERENCE_TIMEOUT} ثانية). النموذج استغرق وقتاً أطول من المتوقع.",
            )

        except groq.APIConnectionError:
            log.error("❌ Cannot connect to Groq API")
            raise HTTPException(
                status_code=502,
                detail="تعذر الاتصال بخوادم Groq.",
            )

        except Exception as e:
            elapsed = round(time.perf_counter() - t0, 2)
            log.error(f"❌ Inference error after {elapsed}s: {e}")
            raise HTTPException(status_code=500, detail=str(e))