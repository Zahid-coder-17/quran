import os
import json
import pandas as pd
from datasets import load_dataset
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

# Configuration
HF_TOKEN = os.getenv("HF_TOKEN")
MODEL_NAME = 'paraphrase-multilingual-MiniLM-L12-v2'
DATASET_NAME = "Buraaq/quran-md-words"

def process_and_index():
    print(f"Loading dataset {DATASET_NAME}...")
    try:
        ds = load_dataset(DATASET_NAME, token=HF_TOKEN, split='train')
        df = pd.DataFrame(ds.remove_columns(['audio']))
    except Exception as e:
        print(f"Error loading dataset: {e}")
        return

    print("Aggregating words into verses (Optimization: Word-to-Verse Mapping)...")
    # Using exact column names found: surah_id, ayah_id, word_en, ayah_ar
    verses = df.groupby(['surah_id', 'ayah_id']).agg({
        'word_en': lambda x: ' '.join([str(w) for w in x]),
        'ayah_ar': 'first',
        'surah_name_en': 'first'
    }).reset_index()

    print(f"Total verses reconstructed: {len(verses)}")

    # Load Model
    print(f"Loading model {MODEL_NAME}...")
    model = SentenceTransformer(MODEL_NAME)
    
    # Move to GPU
    try:
        import torch
        if torch.cuda.is_available():
            model = model.to('cuda')
            print("NVIDIA GPU Detected. Using CUDA for high-speed indexing.")
        else:
            print("No CUDA device found. Using CPU.")
    except Exception as e:
        print(f"Torch/CUDA check failed: {e}")

    # Generate Embeddings
    print("Generating Semantic Embeddings (ML Layer Stage 1)...")
    embeddings = model.encode(verses['word_en'].tolist(), show_progress_bar=True)

    # Create FAISS Index
    print("Building FAISS Vector Index...")
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(np.array(embeddings).astype('float32'))

    # Save metadata and index
    print("Serializing ML artifacts...")
    # Rename columns to match what server.js expects
    verses = verses.rename(columns={'surah_id': 'sura', 'ayah_id': 'ayah', 'word_en': 'translation_en', 'ayah_ar': 'word_ar'})
    verses.to_json('quran_metadata.json', orient='records', force_ascii=False)
    faiss.write_index(index, 'quran_index.faiss')
    
    print("\n--- ML Layer Setup Complete ---")
    print("Metadata: quran_metadata.json")
    print("Index: quran_index.faiss")

if __name__ == "__main__":
    process_and_index()
