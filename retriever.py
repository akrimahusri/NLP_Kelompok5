# retriever.py
# Modul Hybrid Retriever (TF-IDF + BM25)
# Author: Kelompok 5 SINF6054 PBA USK

import json
import re
import numpy as np
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from rank_bm25 import BM25Okapi

class HybridRetriever:
    """Class untuk mengambil paragraf relevan dengan TF-IDF + BM25."""
    
    def __init__(self, corpus_path: str):
        """Load JSON, build TF-IDF & BM25 index."""
        self.corpus = []
        path = Path(corpus_path)
        if path.exists():
            with open(path, 'r', encoding='utf-8') as f:
                self.corpus = json.load(f)
                
        self.documents = [item.get('konteks', '') for item in self.corpus]
        
        # Inisialisasi TF-IDF
        self.tfidf_vectorizer = TfidfVectorizer(
            ngram_range=(1, 2), 
            max_features=50000, 
            sublinear_tf=True
        )
        if self.documents:
            self.tfidf_matrix = self.tfidf_vectorizer.fit_transform(self.documents)
        
        # Inisialisasi BM25
        tokenized_corpus = [doc.lower().split() for doc in self.documents]
        if tokenized_corpus:
            self.bm25 = BM25Okapi(tokenized_corpus)

    def preprocess_query(self, query: str) -> str:
        """Lowercase, hapus URL, dan hapus karakter noise."""
        q = query.lower()
        q = re.sub(r'http\S+|www\S+|https\S+', '', q, flags=re.MULTILINE)
        q = re.sub(r'[^\w\s]', '', q)
        return q

    def retrieve(self, query: str, k: int = 5):
        """Ambil list of (score, paragraf_dict)."""
        if not self.documents:
            return []
            
        clean_query = self.preprocess_query(query)
        if not clean_query:
            return []
            
        # TF-IDF Score
        query_tfidf = self.tfidf_vectorizer.transform([clean_query])
        tfidf_scores = (self.tfidf_matrix * query_tfidf.T).toarray().flatten()
        
        # Normalisasi TF-IDF ke [0, 1]
        max_tfidf = np.max(tfidf_scores) if np.max(tfidf_scores) > 0 else 1
        tfidf_norm = tfidf_scores / max_tfidf
        
        # BM25 Score
        tokenized_query = clean_query.split()
        bm25_scores = self.bm25.get_scores(tokenized_query)
        
        # Normalisasi BM25 ke [0, 1]
        max_bm25 = np.max(bm25_scores) if np.max(bm25_scores) > 0 else 1
        bm25_norm = bm25_scores / max_bm25
        
        # Hybrid Score (alpha = 0.5)
        hybrid_scores = 0.5 * tfidf_norm + 0.5 * bm25_norm
        
        # Ambil top k index
        top_k_idx = np.argsort(hybrid_scores)[::-1][:k]
        
        results = []
        for idx in top_k_idx:
            if hybrid_scores[idx] > 0:
                results.append((float(hybrid_scores[idx]), self.corpus[idx]))
                
        return results
