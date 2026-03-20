import math
import re
from typing import List, Dict

class TFIDFIndex:
    def __init__(self):
        # Instead of just storing a set of doc_ids, we map word -> {doc_id: term_frequency}
        # e.g., "cats": {1: 2, 3: 3} -> cats appeared twice in doc 1, and three times in doc 3.
        self.index: Dict[str, Dict[int, int]] = {}
        self.documents: Dict[int, str] = {}
        # We need to know the total number of documents in our system to do the math later
        self.total_docs = 0

    def add_document(self, doc_id: int, text: str):
        self.documents[doc_id] = text
        self.total_docs += 1
        
        clean_text = re.sub(r'[^\w\s]', '', text)
        words = clean_text.lower().split()
        
        for word in words:
            if word not in self.index:
                self.index[word] = {}
            
            # Count the Term Frequency (TF) of the word in this specific document
            if doc_id not in self.index[word]:
                self.index[word][doc_id] = 0
            self.index[word][doc_id] += 1

    def compute_idf(self, word: str) -> float:
        """
        Calculates the Inverse Document Frequency (IDF) for a word.
        Formula: log10(Total Documents / Number of Documents containing the word)
        """
        if word not in self.index:
            return 0.0
        
        # How many unique documents contain this word?
        doc_count = len(self.index[word])
        
        # log10(N / doc_count). 
        # If a word is in EVERY document (like "the"), N/doc_count = 1. log10(1) = 0!
        return math.log10(self.total_docs / doc_count)

    def search(self, query: str) -> List[tuple]:
        """
        Searches the index and returns a list of (doc_id, total_score), sorted high to low.
        """
        clean_query = re.sub(r'[^\w\s]', '', query)
        query_words = clean_query.lower().split()
        
        # A dictionary to hold the accumulated final score for each matching document
        scores: Dict[int, float] = {}
        
        for word in query_words:
            if word not in self.index:
                continue 
            
            # Step 1: Calculate the rarity of the query word (IDF)
            idf = self.compute_idf(word)
            
            # Step 2: Calculate TF * IDF for every document containing the word
            for doc_id, tf in self.index[word].items():
                if doc_id not in scores:
                    scores[doc_id] = 0.0
                
                # The core formula: Score += Term Frequency * Inverse Document Frequency
                scores[doc_id] += tf * idf
                
        # Sort the documents by score [index 1 of the tuple] in descending order
        sorted_results = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        return sorted_results

# --- Testing out TF-IDF ---
if __name__ == "__main__":
    corpus = {
        1: "Cats are great pets. Cats are fluffy.",
        2: "Dogs are great pets. Dogs are loyal.",
        3: "Cats and dogs are animals. But cats are definitely cats.",
        4: "The quick brown fox jumps over the lazy dog."
    }
    
    idx = TFIDFIndex()
    
    for doc_id, text in corpus.items():
        idx.add_document(doc_id, text)
        
    query = "great cats"
    print(f"\n--- 🔍 Searching for: '{query}' ---")
    results = idx.search(query)
    
    # Inspecting the exact math behind the scenes!
    print(f"Total Documents: {idx.total_docs}")
    print(f"IDF for 'cats': log10({idx.total_docs} / {len(idx.index['cats'])}) = {idx.compute_idf('cats'):.4f}")
    print(f"IDF for 'great': log10({idx.total_docs} / {len(idx.index.get('great', []))}) = {idx.compute_idf('great'):.4f}")
    print(f"IDF for 'are': log10({idx.total_docs} / {len(idx.index['are'])}) = {idx.compute_idf('are'):.4f}  <-- Notice how low this is!\n")
    
    for doc_id, score in results:
        print(f"Score: {score:.4f} | Doc {doc_id} -> {idx.documents[doc_id]}")
