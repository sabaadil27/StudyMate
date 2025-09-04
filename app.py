"""
📘 StudyMate AI-Powered PDF → Q&A System
Compatible with Python 3.9.6
Robust version with error handling for requests
"""

import os
import requests
from pypdf import PdfReader
import json

# -----------------------------
# 1️⃣ Hugging Face API Setup
# -----------------------------
HF_API_TOKEN = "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"  # Replace with your Hugging Face API token
HF_MODEL = "google/flan-t5-xxl"  # 3B model for stable local usage

headers = {
    "Authorization": f"Bearer {HF_API_TOKEN}",
    "x-wait-for-model": "true"
}

def hf_generate(prompt, max_tokens=512, temperature=0.2):
    """
    Calls the Hugging Face Granite API to generate text from a prompt.
    Handles common request errors.
    """
    url = f"https://api-inference.huggingface.co/models/{HF_MODEL}"
    payload = {
        "inputs": prompt,
        "parameters": {
            "max_new_tokens": max_tokens,
            "temperature": temperature,
            "return_full_text": False
        }
    }

    try:
        resp = requests.post(url, headers=headers, json=payload, timeout=600)  # increased timeout
        resp.raise_for_status()
        data = resp.json()
        if isinstance(data, list) and "generated_text" in data[0]:
            return data[0]["generated_text"]
        elif isinstance(data, list):
            return data[0].get("generated_text","")
        return str(data)
    except requests.exceptions.HTTPError as errh:
        print("HTTP Error:", errh)
        return f"HTTP Error: {errh}"
    except requests.exceptions.ConnectionError as errc:
        print("Connection Error:", errc)
        return f"Connection Error: {errc}"
    except requests.exceptions.Timeout as errt:
        print("Timeout Error:", errt)
        return f"Timeout Error: {errt}"
    except requests.exceptions.RequestException as err:
        print("Request Exception:", err)
        return f"Request Exception: {err}"

# -----------------------------
# 2️⃣ Load PDF
# -----------------------------
pdf_path = input("Enter PDF file path: ").strip()
if not os.path.isfile(pdf_path):
    print("❌ File not found. Please check the path.")
    exit()

reader = PdfReader(pdf_path)
text = ""
for page in reader.pages:
    page_text = page.extract_text()
    if page_text:
        text += page_text + "\n"

print(f"✅ PDF loaded. Total characters: {len(text)}")

# -----------------------------
# 3️⃣ Split text into chunks
# -----------------------------
def split_text(text, chunk_size=1200, overlap=200):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks

chunks = split_text(text)
print(f"⚡ Total chunks to process: {len(chunks)}")

# -----------------------------
# 4️⃣ Generate Q&A from chunks
# -----------------------------
qas = []
MAX_CHUNKS = len(chunks)  # process all chunks

for i, chunk in enumerate(chunks[:MAX_CHUNKS]):
    prompt = f"""
You are an assistant that converts study material into concise Q&A flashcards.
From the text below, produce up to 6 Q&A pairs in JSON format.
Each object must have 'question' and 'answer'.
Keep answers short (1-3 sentences) and return only valid JSON.

Text:
{chunk}
"""
    print(f"⚡ Processing chunk {i+1}/{len(chunks)} ...")
    output = hf_generate(prompt)

    # Parse JSON safely
    try:
        parsed = json.loads(output)
        for item in parsed:
            if "question" in item and "answer" in item:
                qas.append({"question": item["question"], "answer": item["answer"]})
    except Exception:
        # fallback: if JSON parsing fails, save raw text
        qas.append({"question": f"Chunk {i+1} (raw output)", "answer": output[:400]})

# -----------------------------
# 5️⃣ Save results to JSON
# -----------------------------
with open("qa_output.json","w", encoding="utf-8") as f:
    json.dump(qas, f, indent=2, ensure_ascii=False)

print(f"\n✅ Generated {len(qas)} Q&A pairs. Saved to 'qa_output.json'.")

# -----------------------------
# 6️⃣ Display first 10 Q&A pairs
# -----------------------------
print("\n📄 First 10 Q&A pairs:")
for idx, qa in enumerate(qas[:10]):
    print(f"\n{idx+1}. Q: {qa['question']}")
    print(f"   A: {qa['answer']}")
