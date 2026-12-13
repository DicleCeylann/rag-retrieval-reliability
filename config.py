"""
Configuration file for RAG Calibration Research System
"""
import os

# Paths
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
RAW_DATA_FILE = os.path.join(PROJECT_ROOT, "data.xlsx")
PROCESSED_DATA_DIR = os.path.join(DATA_DIR, "processed")
CORPUS_FILE = os.path.join(PROCESSED_DATA_DIR, "corpus.json")
EMBEDDINGS_FILE = os.path.join(PROCESSED_DATA_DIR, "embeddings.npy")
FAISS_INDEX_FILE = os.path.join(PROCESSED_DATA_DIR, "faiss_index.bin")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
LOGS_DIR = os.path.join(PROJECT_ROOT, "logs")

# Model Settings
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIM = 384  # all-MiniLM-L6-v2 dimension

# LLM Settings (Phase 2)
LLM_MODEL = "mistralai/Mistral-7B-Instruct-v0.2"
LLM_MAX_LENGTH = 512  # Max tokens for generation
LLM_TEMPERATURE = 0.7
LLM_TOP_P = 0.9
LLM_DO_SAMPLE = True
LLM_BATCH_SIZE = 4  # For batch inference
LLM_DEVICE = "cpu"  # or "cpu" if no GPU

# Retrieval Settings
TOP_K_RETRIEVAL = 5
NORMALIZE_EMBEDDINGS = True

# Corpus Building Strategy
CORPUS_FORMAT = "qa_hybrid"  # Options: "answer_only", "qa_hybrid", "question_only"

# Experiment Settings
RANDOM_SEED = 42
TEST_SPLIT_RATIO = 0.2

# Logging
LOG_LEVEL = "INFO"
