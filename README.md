# 🩺 Gastro-AI

نظام ذكاء اصطناعي طبي يعتمد على تقنية **RAG (Retrieval-Augmented Generation)** للإجابة على التساؤلات المتعلقة بأمراض الجهاز الهضمي استناداً إلى أوراق بحثية طبية موثوقة.

يستخدم **Groq API** كخادم نماذج مُحسَّن يدير الاستدلال بكفاءة عالية وبسرعة فائقة.

---

## 📁 هيكلية المشروع

```text
Gastro-AI/
├── data/
│   ├── *.pdf                         # ملفات الـ PDF الطبية
│   ├── knowledge.txt                 # النص المستخرج (بعد تشغيل ingest.py)
│   └── chroma_db/                    # قاعدة البيانات المتجهة (ChromaDB)
├── ingest.py                         # استخراج النصوص من ملفات الـ PDF
├── vectorstore.py                    # تقسيم النصوص وتوليد الـ Embeddings وحفظها
├── chat.py                           # محادثة تفاعلية عبر التيرمينال
├── api.py                            # سيرفر FastAPI (يتصل بـ Groq)
├── index.html                        # واجهة المستخدم (سجل استشارة Gastro)
├── requirements.txt                  # قائمة الحزم المطلوبة
├── run_api.bat                       # تشغيل السيرفر بنقرة واحدة
└── README.md                         # هذا الملف
```

---

## 🚀 التثبيت والتشغيل خطوة بخطوة

### 1. إعداد Groq API
قم بالتسجيل في [Groq](https://console.groq.com/) واحصل على مفتاح API الخاص بك.
قم بإنشاء متغير بيئة باسم `GROQ_API_KEY` وقم بتعيينه لمفتاحك:
```cmd
set GROQ_API_KEY=your_api_key_here
```

### 2. تثبيت مكتبات Python
```bash
pip install -r requirements.txt
```

### 3. تجهيز قاعدة المعرفة (مرة واحدة أو عند إضافة PDF جديد)
```bash
python ingest.py
python vectorstore.py
```

### 4. تشغيل التطبيق

#### 🌐 واجهة الويب (الأفضل)
1. شغّلي ملف **`run_api.bat`** بالنقر المزدوج (يشغّل السيرفر)
2. افتحي **`index.html`** في المتصفح

#### 💻 المحادثة عبر التيرمينال
```bash
python chat.py
```

---

## ⚙️ إعدادات متقدمة

| متغير البيئة | الافتراضي | الوصف |
|---|---|---|
| `GROQ_API_KEY` | (مطلوب) | مفتاح API الخاص بـ Groq |
| `GROQ_MODEL` | `openai/gpt-oss-120b` | اسم النموذج |
| `INFERENCE_TIMEOUT` | `120` | مهلة الاستدلال بالثواني |
