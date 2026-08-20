from pathlib import Path
from pypdf import PdfReader

# تحديد المسارات بدقة
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_FILE = DATA_DIR / "knowledge.txt"

# إنشاء مجلد data إذا لم يكن موجوداً
DATA_DIR.mkdir(parents=True, exist_ok=True)

# البحث عن ملفات PDF داخل مجلد data
pdf_files = list(DATA_DIR.glob("*.pdf"))

if not pdf_files:
    print(f"❌ لم يتم العثور على أي ملفات PDF في: {DATA_DIR}")
    print("يرجى وضع ملفات الـ PDF الطبية داخل مجلد data والمحاولة مجدداً.")
    exit(1)

combined_text = ""

for pdf_path in pdf_files:
    print(f"📄 جاري قراءة الملف: {pdf_path.name}...")
    try:
        reader = PdfReader(str(pdf_path))
        extracted_pages = 0
        for i, page in enumerate(reader.pages):
            page_text = page.extract_text()
            if page_text:
                combined_text += f"\n--- [Source: {pdf_path.name} | Page: {i+1}] ---\n"
                combined_text += page_text.strip() + "\n\n"
                extracted_pages += 1
        print(f"  ✅ تم استخراج {extracted_pages} صفحة من {len(reader.pages)} صفحة.")
    except Exception as e:
        print(f"  ❌ خطأ أثناء قراءة {pdf_path.name}: {e}")

# حفظ النص المجمع في ملف knowledge.txt
with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
    file.write(combined_text)

print(f"\n🎉 تم استخراج النصوص بنجاح وحفظها في: {OUTPUT_FILE}")
print(f"📊 إجمالي حجم النص: {len(combined_text):,} حرف.")
print("\n--- عينة من أول 500 حرف: ---")
print(combined_text[:500])