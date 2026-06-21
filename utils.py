# utils.py
# Berbagai fungsi pembantu (helper)
# Author: Kelompok 5 SINF6054 PBA USK

import re
import string

def normalize_answer(s: str) -> str:
    """Lowercase, hapus tanda baca, dan hapus artikel BI."""
    if not s:
        return ""
    
    s = s.lower()
    s = "".join(ch for ch in s if ch not in string.punctuation)
    
    articles = ["yang", "dan", "di", "ke", "dari", "adalah"]
    words = s.split()
    words = [w for w in words if w not in articles]
    
    return " ".join(words)

def hitung_em(pred: str, truth: str) -> float:
    """Hitung Exact Match (EM)."""
    if not pred or not truth:
        return 0.0
    return 1.0 if normalize_answer(pred) == normalize_answer(truth) else 0.0

def hitung_f1(pred: str, truth: str) -> float:
    """Hitung skor F1."""
    if not pred or not truth:
        return 0.0
    
    pred_tokens = normalize_answer(pred).split()
    truth_tokens = normalize_answer(truth).split()
    
    if len(pred_tokens) == 0 or len(truth_tokens) == 0:
        return float(pred_tokens == truth_tokens)
    
    common_tokens = set(pred_tokens) & set(truth_tokens)
    if not common_tokens:
        return 0.0
    
    prec = len(common_tokens) / len(pred_tokens)
    rec = len(common_tokens) / len(truth_tokens)
    
    return 2 * (prec * rec) / (prec + rec)

def format_skor(score: float) -> str:
    """Format skor ke persen dengan 2 desimal."""
    return f"{score * 100:.2f}%"

def highlight_keywords(teks: str, keywords: str) -> str:
    """Highlight keywords dari pertanyaan di dalam teks konteks."""
    if not teks or not keywords:
        return teks
        
    # Ambil kata penting (buang stopword sederhana dan punctuation)
    stop_words = ["apa", "siapa", "kapan", "dimana", "di", "mana", "mengapa", "kenapa", "bagaimana", "yang", "dan", "ke", "dari", "adalah", "terletak", "berada"]
    words = keywords.lower().split()
    clean_words = []
    for w in words:
        w_clean = "".join(ch for ch in w if ch not in string.punctuation)
        if w_clean and w_clean not in stop_words:
            clean_words.append(w_clean)
            
    if not clean_words:
        return teks
        
    pattern = re.compile(r'\b(' + '|'.join(map(re.escape, clean_words)) + r')\b', re.IGNORECASE)
    highlighted = pattern.sub(r'<strong style="color:#0D9488">\1</strong>', teks)
    return highlighted
