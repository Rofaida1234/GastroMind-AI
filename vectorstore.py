from pathlib import Path
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

# تحديد المسارات بدقة
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
KNOWLEDGE_FILE = DATA_DIR / "knowledge.txt"
CHROMA_DIR = DATA_DIR / "chroma_db"

if not KNOWLEDGE_FILE.exists():
    print(f"❌ لم يتم العثور على ملف: {KNOWLEDGE_FILE}")
    print("يرجى تشغيل ingest.py أولاً لاستخراج النصوص من ملفات الـ PDF.")
    exit(1)

print("📖 1. جاري قراءة ملف المعرفة...")
loader = TextLoader(str(KNOWLEDGE_FILE), encoding="utf-8")
documents = loader.load()

print("✂️ 2. جاري تقسيم النص إلى Chunks...")
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
    separators=["\n\n", "\n", ". ", " ", ""]
)

chunks = text_splitter.split_documents(documents)
print(f"  📊 إجمالي عدد الـ Chunks: {len(chunks)}")

print("🧠 3. جاري تهيئة نموذج Embeddings...")
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

print(f"💾 4. جاري إنشاء وحفظ قاعدة البيانات المتجهة (ChromaDB) في: {CHROMA_DIR}...")
vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory=str(CHROMA_DIR)
)

print("\n🎉 تم إنشاء وحفظ Vector Database بنجاح! أصبح بإمكانك تشغيل api.py أو chat.py الآن.")