import os
import asyncio
from pathlib import Path
from dotenv import load_dotenv
load_dotenv()

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from groq import AsyncGroq

BASE_DIR = Path('c:/Users/Microsoft/Downloads/Gastro-AI')
CHROMA_DIR = BASE_DIR / 'data' / 'chroma_db'

async def test():
    embeddings = HuggingFaceEmbeddings(model_name='sentence-transformers/all-MiniLM-L6-v2')
    vectorstore = Chroma(persist_directory=str(CHROMA_DIR), embedding_function=embeddings)
    
    question = 'What is GERD?'
    results = vectorstore.similarity_search(question, k=5)
    context = '\n\n'.join(doc.page_content for doc in results)[:6000]
    
    print('--- CONTEXT ---')
    print(context)
    print('--- END CONTEXT ---')
    
    client = AsyncGroq(api_key=os.getenv('GROQ_API_KEY'))
    sys_prompt = "You are Gastro-AI. Answer using ONLY the provided documents. Do NOT invent facts. If not found, say: 'Information not found.' Always reply in the same language as the question."
    msg = f"The following are excerpts from trusted medical documents. Use them to answer the question below.\n\n--- START OF MEDICAL DOCUMENTS ---\n{context}\n--- END OF MEDICAL DOCUMENTS ---\n\nQuestion: {question}"
    
    print("\nSending to Groq...")
    resp = await client.chat.completions.create(
        model='openai/gpt-oss-120b',
        messages=[{'role': 'system', 'content': sys_prompt}, {'role': 'user', 'content': msg}],
        temperature=0.0
    )
    print('\nANSWER:', resp.choices[0].message.content)

asyncio.run(test())
