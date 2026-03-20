import math
from typing import List

def calculate_mrr(ranked_doc_ids: List[int], relevant_doc_ids: List[int]) -> float:
    """
    Mean Reciprocal Rank (MRR)
    Finds the FIRST relevant document in the ranked list, and returns 1/rank.
    """
    # Enumerate gives us (1, doc_id_1), (2, doc_id_2)...
    for rank, doc_id in enumerate(ranked_doc_ids, start=1):
        if doc_id in relevant_doc_ids:
            return 1.0 / rank # The moment we find a hit, we return immediately!
    return 0.0

def calculate_dcg(ranked_doc_ids: List[int], relevance_scores: dict, k: int) -> float:
    """Discounted Cumulative Gain (DCG) at rank k"""
    dcg = 0.0
    for rank, doc_id in enumerate(ranked_doc_ids[:k], start=1):
        # Grab the true human-annotated relevance score (0.0 if not found)
        rel = relevance_scores.get(doc_id, 0.0)
        
        # The Math: (2^rel - 1) / log2(rank + 1)
        # The numerator heavily rewards highly relevant documents (e.g. 2^3 = 8 points)
        # The denominator heavily penalizes documents that are ranked lower (e.g. log2(10) reduces the points)
        numerator = 2**rel - 1
        denominator = math.log2(rank + 1)
        dcg += numerator / denominator
        
    return dcg

def calculate_ndcg(ranked_doc_ids: List[int], relevance_scores: dict, k: int) -> float:
    """
    Normalized Discounted Cumulative Gain (nDCG) at rank k
    nDCG = DCG / Ideal DCG
    """
    # 1. Calculate the actual DCG based on our engine's ranking
    actual_dcg = calculate_dcg(ranked_doc_ids, relevance_scores, k)
    
    # 2. Figure out what the literal "perfect" ranking would have been
    # We sort all known documents by their true relevance score in descending order
    ideal_ranking = sorted(relevance_scores.keys(), key=lambda d: relevance_scores[d], reverse=True)
    
    # 3. Calculate the Ideal DCG assuming our engine ordered them perfectly
    ideal_dcg = calculate_dcg(ideal_ranking, relevance_scores, k)
    
    if ideal_dcg == 0.0:
        return 0.0
        
    # Normalized score between 0.0 and 1.0
    return actual_dcg / ideal_dcg

# --- Testing out our Evaluation Metrics ---
if __name__ == "__main__":
    # Let's pretend a user searched for: "Fluffy white dogs"
    
    # Human annotators read our 4 docs and told us the undeniable absolute truth:
    # Scale: 3=Perfect, 2=Good, 1=Okay, 0=Irrelevant
    true_relevance = {
        101: 3.0,  # "Top 10 fluffy white dog breeds"
        102: 2.0,  # "How to groom a white dog"
        103: 1.0,  # "Dogs in general"
        104: 0.0   # "Cats are cool"
    }
    
    # For MRR, there are no "shades of grey", it's binary. We declare a "hit" if the document is highly relevant (Score 2+).
    relevant_for_mrr = [101, 102]
    
    # --- Scenario 1: A Terrible Search Engine ---
    engine_A_ranking = [104, 103, 102, 101] # It ranked them completely backwards!
    
    print("\n--- 🔴 Engine A (The Terrible Engine) ---")
    print(f"MRR: {calculate_mrr(engine_A_ranking, relevant_for_mrr):.4f}")
    print(f"nDCG@3: {calculate_ndcg(engine_A_ranking, true_relevance, k=3):.4f}")
    
    # --- Scenario 2: A Perfect Search Engine ---
    engine_B_ranking = [101, 102, 103, 104] # It achieved perfection.
    
    print("\n--- 🟢 Engine B (The Perfect Engine) ---")
    print(f"MRR: {calculate_mrr(engine_B_ranking, relevant_for_mrr):.4f}")
    print(f"nDCG@3: {calculate_ndcg(engine_B_ranking, true_relevance, k=3):.4f}")
