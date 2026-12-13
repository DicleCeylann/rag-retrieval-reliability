"""
Step 2: Build FAISS Index
Generates embeddings and creates FAISS index for retrieval
"""
import sys
import logging
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import *
from src.utils import setup_logging, ensure_dir
from src.corpus_builder import CorpusBuilder
from src.retrieval_engine import RetrievalEngine


def main():
    # Setup logging
    ensure_dir(LOGS_DIR)
    ensure_dir(PROCESSED_DATA_DIR)
    setup_logging(log_dir=LOGS_DIR, log_level=LOG_LEVEL)
    
    logger = logging.getLogger(__name__)
    logger.info("=" * 80)
    logger.info("STEP 2: BUILD FAISS INDEX")
    logger.info("=" * 80)
    
    # Step 1: Load corpus
    logger.info("\n--- Loading Corpus ---")
    corpus = CorpusBuilder.load_corpus(CORPUS_FILE)
    
    # Step 2: Initialize retrieval engine
    logger.info("\n--- Initializing Retrieval Engine ---")
    logger.info(f"Embedding model: {EMBEDDING_MODEL}")
    logger.info(f"Normalize embeddings: {NORMALIZE_EMBEDDINGS}")
    
    retrieval_engine = RetrievalEngine(
        model_name=EMBEDDING_MODEL,
        normalize_embeddings=NORMALIZE_EMBEDDINGS
    )
    
    # Step 3: Build index
    logger.info("\n--- Generating Embeddings and Building Index ---")
    embeddings = retrieval_engine.build_index(
        corpus=corpus,
        save_path=EMBEDDINGS_FILE
    )
    
    logger.info(f"Embeddings shape: {embeddings.shape}")
    logger.info(f"Embeddings saved to: {EMBEDDINGS_FILE}")
    
    # Step 4: Save FAISS index
    logger.info("\n--- Saving FAISS Index ---")
    retrieval_engine.save_index(FAISS_INDEX_FILE)
    
    logger.info("\n" + "=" * 80)
    logger.info("STEP 2 COMPLETED SUCCESSFULLY")
    logger.info(f"FAISS index saved to: {FAISS_INDEX_FILE}")
    logger.info(f"Index size: {retrieval_engine.index.ntotal} vectors")
    logger.info("=" * 80)


if __name__ == "__main__":
    main()
