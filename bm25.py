import math
import re
from typing import List, Dict

class BM25Index:
    def __init__(self, k1=1.5, b=0.75):
        # The two magical tunable parameters of BM25
        self.k1 = k1  # Controls "Term Frequency Saturation"
        self.b = b    # Controls "Document Length Normalization"
        
        self.index: Dict[str, Dict[int, int]] = {}
        self.documents: Dict[int, str] = {}
        
        # To do length normalization, we MUST track every document's length!
        self.doc_lengths: Dict[int, int] = {}
        self.total_docs = 0
        self.total_words = 0

    def add_document(self, doc_id: int, text: str):
        self.documents[doc_id] = text
        self.total_docs += 1
        
        clean_text = re.sub(r'[^\w\s]', '', text)
        words = clean_text.lower().split()
        
        # 1. Track the length of THIS specific document in total words
        doc_length = len(words)
        self.doc_lengths[doc_id] = doc_length
        self.total_words += doc_length
        
        for word in words:
            if word not in self.index:
                self.index[word] = {}
            if doc_id not in self.index[word]:
                self.index[word][doc_id] = 0
            self.index[word][doc_id] += 1

    def compute_idf(self, word: str) -> float:
        if word not in self.index:
            return 0.0
        doc_count = len(self.index[word])
        # Standard BM25 IDF formula. The +0.5 smooths it out so we never divide by zero!
        return math.log10(1 + (self.total_docs - doc_count + 0.5) / (doc_count + 0.5))

    def search(self, query: str) -> List[tuple]:
        clean_query = re.sub(r'[^\w\s]', '', query)
        query_words = clean_query.lower().split()
        
        # 2. Calculate the Average Document Length (avgdl) across the entire corpus
        avgdl = self.total_words / max(1, self.total_docs)
        
        scores: Dict[int, float] = {}
        
        for word in query_words:
            if word not in self.index:
                continue
                
            idf = self.compute_idf(word)
            
            for doc_id, tf in self.index[word].items():
                if doc_id not in scores:
                    scores[doc_id] = 0.0
                
                # The length of this specific document we are currently scoring
                dl = self.doc_lengths[doc_id]
                
                # THE BM25 MATH (We replaced pure 'tf' with this monstrosity!)
                # Notice how (dl / avgdl) is in the denominator. 
                # If dl is huge compared to the average, the denominator grows, and the score drops!
                numerator = tf * (self.k1 + 1)
                denominator = tf + self.k1 * (1 - self.b + self.b * (dl / avgdl))
                bm25_tf = numerator / denominator
                
                # Final Score for this word
                scores[doc_id] += idf * bm25_tf
                
        sorted_results = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        return sorted_results

# --- Testing BM25 vs Our Long Novel ---
if __name__ == "__main__":
    
    # Notice: Doc 1 has "cats" TWICE.
    # Notice: Doc 80 has "cats" THREE times, but is drastically longer.
    corpus = {
        1: "Cats are great pets. Cats are fluffy.",  # A short tweet completely about cats
        80: "Cats " * 3 + "history " * 100           # A simulation of a long history textbook 
    }
    
    # We turn on length normalization by setting b=0.75
    idx = BM25Index(k1=1.5, b=0.75)
    for doc_id, text in corpus.items():
        idx.add_document(doc_id, text)
        
    query = "cats"
    print(f"\n--- 🔍 BM25 Search for: '{query}' ---")
    results = idx.search(query)
    
    for doc_id, score in results:
        preview = idx.documents[doc_id][:50] + ("..." if len(idx.documents[doc_id]) > 50 else "")
        print(f"Score: {score:.4f} | Doc {doc_id} -> {preview}")
