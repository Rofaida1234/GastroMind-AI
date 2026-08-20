"""Quick test: list Groq models and test a few."""
import os
from dotenv import load_dotenv
load_dotenv()

from groq import Groq

client = Groq(api_key=os.getenv("GROQ_API_KEY"), timeout=30)

print("Available Groq models:")
print("-" * 50)
models = client.models.list()
for m in models.data:
    print(f"  {m.id}  (owned by: {m.owned_by})")

# Test a few models with a simple prompt
test_models = []
for m in models.data:
    mid = m.id
    # skip whisper/image/embedding models
    if any(x in mid.lower() for x in ["whisper", "tts", "guard", "embed", "vision", "scout"]):
        continue
    test_models.append(mid)

print(f"\nTesting {len(test_models)} chat models with: 'What is GERD? Answer in one sentence.'")
print("=" * 60)

for model_id in test_models:
    try:
        resp = client.chat.completions.create(
            model=model_id,
            messages=[{"role": "user", "content": "What is GERD? Answer in one sentence."}],
            max_tokens=100,
            temperature=0.0,
        )
        answer = resp.choices[0].message.content.strip() if resp.choices[0].message.content else "(EMPTY)"
        status = "OK" if len(answer) > 5 else "BAD"
        print(f"\n[{status}] {model_id}")
        print(f"     {answer[:150]}")
    except Exception as e:
        print(f"\n[ERR] {model_id}")
        print(f"     {str(e)[:120]}")
