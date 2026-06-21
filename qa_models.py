# qa_models.py
# Modul Load Model & Inference
# Author: Kelompok 5 SINF6054 PBA USK

import os
from pathlib import Path
import re

class QAModelManager:
    """Class untuk load dan inferensi model QA."""
    
    def __init__(self):
        """Inisialisasi semua model"""
        self.indobert_pipeline = None
        self.xlmr_pipeline = None
        
    def load_models(self):
        """Load IndoBERT & XLM-R. Gunakan Transformers Pipeline."""
        try:
            # Cegah TF diload oleh transformers agar tidak bentrok
            os.environ["USE_TF"] = "0"
            os.environ["USE_TORCH"] = "1"
            from transformers import pipeline
        except ImportError:
            return

        indobert_path = Path("models/model_indobert")
        xlmr_path = Path("models/model_xlmr")
        
        if indobert_path.exists():
            try:
                self.indobert_pipeline = pipeline(
                    "question-answering", 
                    model=str(indobert_path), 
                    tokenizer=str(indobert_path)
                )
            except Exception as e:
                print(f"Gagal load IndoBERT: {e}")
                
        if xlmr_path.exists():
            try:
                self.xlmr_pipeline = pipeline(
                    "question-answering", 
                    model=str(xlmr_path), 
                    tokenizer=str(xlmr_path)
                )
            except Exception as e:
                print(f"Gagal load XLM-R: {e}")

    def answer_indobert(self, question: str, context: str) -> dict:
        """Prediksi dengan IndoBERT."""
        if not self.indobert_pipeline:
            return {"answer": "Model IndoBERT belum siap.", "score": 0.0}
            
        try:
            res = self.indobert_pipeline(question=question, context=context)
            return {"answer": res['answer'], "score": res['score']}
        except Exception as e:
            return {"answer": f"Error IndoBERT: {str(e)}", "score": 0.0}

    def answer_xlmr(self, question: str, context: str) -> dict:
        """Prediksi dengan XLM-R."""
        if not self.xlmr_pipeline:
            return {"answer": "Model XLM-R belum siap.", "score": 0.0}
            
        try:
            res = self.xlmr_pipeline(question=question, context=context)
            return {"answer": res['answer'], "score": res['score']}
        except Exception as e:
            return {"answer": f"Error XLM-R: {str(e)}", "score": 0.0}

    def answer_tfidf(self, question: str, retriever) -> dict:
        """Baseline prediksi: kembalikan kalimat paling relevan dari konteks."""
        results = retriever.retrieve(question, k=1)
        if not results:
            return {"answer": "Tidak ada konteks yang relevan.", "score": 0.0}
            
        score, context_dict = results[0]
        context = context_dict.get('konteks_asli', context_dict.get('konteks', ''))
        
        from sklearn.metrics.pairwise import cosine_similarity
        
        # Split kalimat
        sentences = re.split(r'(?<=[.!?]) +', context)
        if not sentences:
            return {"answer": context, "score": score}
            
        try:
            tfidf = retriever.tfidf_vectorizer
            sentence_vectors = tfidf.transform(sentences)
            query_vector = tfidf.transform([retriever.preprocess_query(question)])
            
            sims = cosine_similarity(query_vector, sentence_vectors).flatten()
            best_idx = int(sims.argmax())
            best_sentence = sentences[best_idx]
            
            return {"answer": best_sentence, "score": float(sims[best_idx]) * float(score)}
        except Exception as e:
            return {"answer": context[:100] + "...", "score": score}

    def answer_all(self, question: str, retriever) -> dict:
        """Return dict jawaban semua model untuk konteks terbaik."""
        results = retriever.retrieve(question, k=1)
        if not results:
            return {
                "indobert": {"answer": "Tidak ada konteks relevan", "score": 0.0},
                "xlmr": {"answer": "Tidak ada konteks relevan", "score": 0.0},
                "tfidf": {"answer": "Tidak ada konteks relevan", "score": 0.0},
                "context": ""
            }
            
        score, context_dict = results[0]
        context = context_dict.get('konteks_asli', context_dict.get('konteks', ''))
        
        return {
            "indobert": self.answer_indobert(question, context),
            "xlmr": self.answer_xlmr(question, context),
            "tfidf": self.answer_tfidf(question, retriever),
            "context": context
        }
