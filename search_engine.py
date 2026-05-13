from fastapi import FastAPI
from pydantic import BaseModel
import faiss
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer, CrossEncoder
import uvicorn
import os

app = FastAPI()

# ML LAYER CONFIGURATION
BI_ENCODER_MODEL = 'paraphrase-multilingual-MiniLM-L12-v2'
CROSS_ENCODER_MODEL = 'cross-encoder/ms-marco-MiniLM-L-6-v2'

print("Initializing ML Layer...")
# 1. Bi-Encoder for fast retrieval
bi_encoder = SentenceTransformer(BI_ENCODER_MODEL)
# 2. Cross-Encoder for high-precision reranking
cross_encoder = CrossEncoder(CROSS_ENCODER_MODEL)

# Load Index and Metadata
index = faiss.read_index('quran_index.faiss')
metadata = pd.read_json('quran_metadata.json')

# Move models to GPU
if os.environ.get('CUDA_VISIBLE_DEVICES') or True:
    try:
        bi_encoder = bi_encoder.to('cuda')
        # CrossEncoder handles device internally or via model.to
        print("ML Models moved to NVIDIA GPU.")
    except Exception as e:
        print(f"GPU move failed, using CPU: {e}")

print("ML Search Engine Ready!")

class SearchQuery(BaseModel):
    query: str
    top_k: int = 3
    candidate_size: int = 20 # Number of initial candidates to rerank

@app.post("/search")
async def perform_search(data: SearchQuery):
    # STAGE 1: Bi-Encoder Retrieval
    query_vector = bi_encoder.encode([data.query])
    distances, indices = index.search(np.array(query_vector).astype('float32'), data.candidate_size)
    
    candidates = []
    for idx in indices[0]:
        if idx != -1:
            candidates.append(metadata.iloc[idx])
    
    # STAGE 2: Cross-Encoder Reranking (The "Advanced ML" step)
    # This analyzes the actual relationship between the query and each candidate verse
    cross_inputs = [[data.query, c['translation_en']] for c in candidates]
    cross_scores = cross_encoder.predict(cross_inputs)
    
    # Combine scores and sort
    for i, candidate in enumerate(candidates):
        candidate['ml_score'] = float(cross_scores[i])
    
    # Sort by cross-encoder score (descending)
    candidates.sort(key=lambda x: x['ml_score'], reverse=True)
    
    # Format top results
    final_results = []
    for c in candidates[:data.top_k]:
        final_results.append({
            "surah_number": int(c['sura']),
            "ayah_number": int(c['ayah']),
            "arabic": c['word_ar'],
            "translation": c['translation_en'],
            "semantic_score": c['ml_score']
        })
        
    return final_results

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=5001)
