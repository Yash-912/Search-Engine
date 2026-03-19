import re
from typing import List, Dict

class InvertedIndex:
    def __init__(self):
        # Maps a word (string) to a set of document IDs (integers)
        self.index: Dict[str, set] = {}
        # Stores original text so we can fetch it when we find a match
        self.documents: Dict[int, str] = {}

    def add_document(self, doc_id: int, text: str):
        # 1. Save the original document for retrieval later
        self.documents[doc_id] = text
        
        # 2. Basic tokenization: make everything lowercase, strip punctuation, and split
        # We use regex to remove anything that isn't a word character (\w) or whitespace (\s)
        clean_text = re.sub(r'[^\w\s]', '', text)
        words = clean_text.lower().split()
        
        # 3. Add the doc ID to our index dict for every single word
        for word in words:
            # If we've never seen this word before, initialize an empty set
            if word not in self.index:
                self.index[word] = set()
            
            # Put the doc_id into the set! Sets automatically handle duplicates,
            # so if a word appears 10 times in doc 1, it's still just {1}
            self.index[word].add(doc_id)

    def search_and(self, query: str) -> set:
        # Tokenize the search query exactly the same way we did the documents!
        clean_query = re.sub(r'[^\w\s]', '', query)
        query_words = clean_query.lower().split()
        
        # Edge case: Empty query or the first word isn't in our index at all
        if not query_words or query_words[0] not in self.index:
            return set()
            
        # We aggressively filter down instead of building up.
        # Start with the set of documents that contain the FIRST query word.
        matching_docs = self.index[query_words[0]]
        
        # Now, SUCCESSIVELY intersect with the sets of the remaining words
        for i in range(1, len(query_words)):
            word = query_words[i]
            if word not in self.index:
                return set() # If any word is missing, there is NO "AND" match possible!
            
            # Find the intersection! Keep only IDs present in BOTH sets.
            matching_docs = matching_docs.intersection(self.index[word])
            
        return matching_docs

# --- Testing out our Inverted Index ---
if __name__ == "__main__":
    corpus = {
        1: "Cats are great",
        2: "Dogs are great",
        3: "Cats and dogs are animals"
    }
    
    idx = InvertedIndex()
    
    # Tell the index to process our toy corpus
    for doc_id, text in corpus.items():
        idx.add_document(doc_id, text)
        
    print("--- 📚 Our Inverted Index Dictionary ---")
    for word, doc_ids in sorted(idx.index.items()):
        print(f"'{word}': {doc_ids}")
        
    print("\n--- 🔍 Let's do some search testing ---")
    
    # Test 1: Finding overlap (AND logic)
    query_1 = "great cats"
    result_1 = idx.search_and(query_1)
    print(f"Query: '{query_1}' -> Found in Document IDs: {result_1}")
    for res_id in result_1:
         print(f"   -> Retrieved: {idx.documents[res_id]}")
