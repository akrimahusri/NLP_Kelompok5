# groq_polish.py
# Modul integrasi Groq LLM
# Author: Kelompok 5 SINF6054 PBA USK

import os
from groq import Groq

def polish_answer(raw_answer: str, question: str, context: str) -> str:
    """Merapikan jawaban menggunakan Groq LLM (llama3-8b-8192)."""
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        return raw_answer
        
    try:
        client = Groq(api_key=api_key)
        
        system_prompt = (
            "Kamu adalah asisten wisata Aceh yang ramah dan informatif. "
            "Tugasmu merapikan jawaban mentah dari model QA menjadi kalimat yang "
            "natural, sopan, dan informatif dalam Bahasa Indonesia. "
            "Jika jawaban mentah kosong atau tidak relevan, jawab berdasarkan konteks. "
            "Jawab maksimal 3 kalimat. Jangan tambahkan informasi yang tidak ada di konteks."
        )
        
        user_prompt = (
            f"Pertanyaan: {question}\n"
            f"Konteks: {context[:500]}\n"
            f"Jawaban mentah: {raw_answer}\n"
            f"Rapikan jawaban ini:"
        )
        
        completion = client.chat.completions.create(
            model="llama3-8b-8192",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.3,
            max_tokens=150,
            top_p=1,
            stream=False,
            stop=None,
        )
        
        return completion.choices[0].message.content.strip()
    except Exception as e:
        return raw_answer
