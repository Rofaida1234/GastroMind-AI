import requests

questions = [
    "What is GERD?",
    "What digestive diseases are linked to long COVID?",
    "What is the hazard ratio for GERD in COVID patients?",
]

for q in questions:
    print(f"Q: {q}")
    try:
        r = requests.post("http://127.0.0.1:8000/ask", json={"question": q}, timeout=120)
        data = r.json()
        answer = data.get("answer", data.get("detail", "?"))
        time_s = data.get("inference_time_seconds", "?")
        print(f"   Status: {r.status_code}")
        print(f"   Answer: {answer[:250]}")
        print(f"   Time: {time_s}s")
    except Exception as e:
        print(f"   ERROR: {e}")
    print()
