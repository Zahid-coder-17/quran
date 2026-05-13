import json
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer, CrossEncoder
import faiss
import time

# Models
BI_MODEL = 'paraphrase-multilingual-MiniLM-L12-v2'
CROSS_MODEL = 'cross-encoder/ms-marco-MiniLM-L-6-v2'

# Test Queries (Ground Truth Challenges)
TEST_QUERIES = [
    "Patience during difficult times",
    "The importance of charity and helping the poor",
    "Seeking knowledge and wisdom",
    "Maintaining family ties and respect for parents",
    "The oneness of God and faith"
]

def evaluate_system():
    print("--- RAG Evaluation System ---")
    print(f"Loading Bi-Encoder: {BI_MODEL}")
    bi_encoder = SentenceTransformer(BI_MODEL)
    
    print(f"Loading Cross-Encoder: {CROSS_MODEL}")
    cross_encoder = CrossEncoder(CROSS_MODEL)
    
    print("Loading Index and Metadata...")
    index = faiss.read_index('quran_index.faiss')
    metadata = pd.read_json('quran_metadata.json')

    report = []

    for query in TEST_QUERIES:
        print(f"\nEvaluating Query: '{query}'")
        start_time = time.time()
        
        # Stage 1: Bi-Encoder Retrieval
        query_vector = bi_encoder.encode([query])
        distances, indices = index.search(np.array(query_vector).astype('float32'), 10)
        
        initial_results = [metadata.iloc[idx] for idx in indices[0] if idx != -1]
        bi_scores = [float(d) for d in distances[0]]
        
        # Stage 2: Cross-Encoder Reranking
        cross_inputs = [[query, res['translation_en']] for res in initial_results]
        cross_scores = cross_encoder.predict(cross_inputs)
        
        # Analysis
        latency = (time.time() - start_time) * 1000
        
        # Rank by Cross-Encoder
        ranked_indices = np.argsort(cross_scores)[::-1]
        top_ayah = initial_results[ranked_indices[0]]
        top_score = cross_scores[ranked_indices[0]]
        
        # Check for "Rank Swap" (Did reranking change the top result?)
        rank_swap = ranked_indices[0] != 0
        
        report.append({
            "query": query,
            "top_ayah": f"{top_ayah['sura']}:{top_ayah['ayah']}",
            "initial_top_dist": bi_scores[0],
            "reranked_top_score": float(top_score),
            "latency_ms": latency,
            "rerank_improvement": "YES" if rank_swap else "NO"
        })
        
        print(f"Result: {top_ayah['sura']}:{top_ayah['ayah']} | ML Score: {top_score:.4f} | Swap: {rank_swap}")

    # Final Summary
    eval_df = pd.DataFrame(report)
    print("\n--- Evaluation Summary ---")
    print(eval_df[['query', 'top_ayah', 'reranked_top_score', 'latency_ms', 'rerank_improvement']])
    
    # Save to file
    eval_df.to_json('semantic_evaluation_results.json', orient='records')
    print("\nFull evaluation report saved to 'semantic_evaluation_results.json'")

if __name__ == "__main__":
    evaluate_system()
