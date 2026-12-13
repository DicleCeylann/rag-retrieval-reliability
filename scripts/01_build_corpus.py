"""
Step 1: Process Data and Build Corpus
Loads Excel data, creates QA dataset, and builds retrieval corpus
"""
import sys
import logging
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import *
from src.utils import setup_logging, ensure_dir
from src.data_processing import DataLoader, create_qa_dataset
from src.corpus_builder import CorpusBuilder


def main():
    # Setup logging
    ensure_dir(LOGS_DIR)
    ensure_dir(PROCESSED_DATA_DIR)
    setup_logging(log_dir=LOGS_DIR, log_level=LOG_LEVEL)
    
    logger = logging.getLogger(__name__)
    logger.info("=" * 80)
    logger.info("STEP 1: DATA PROCESSING AND CORPUS BUILDING")
    logger.info("=" * 80)
    
    # Step 1: Load and process data
    logger.info("\n--- Loading Excel Data ---")
    data_loader = DataLoader(RAW_DATA_FILE)
    df_combined = data_loader.load_and_process()
    
    # Display sample
    logger.info(f"\nSample QA pairs:")
    for idx in range(min(3, len(df_combined))):
        logger.info(f"\nQ: {df_combined.iloc[idx]['question']}")
        logger.info(f"A: {df_combined.iloc[idx]['answer']}")
    
    # Step 2: Create QA dataset
    logger.info("\n--- Creating QA Dataset ---")
    qa_dataset = create_qa_dataset(df_combined)
    
    # Step 3: Build corpus
    logger.info("\n--- Building Retrieval Corpus ---")
    logger.info(f"Corpus format: {CORPUS_FORMAT}")
    
    corpus_builder = CorpusBuilder(corpus_format=CORPUS_FORMAT)
    corpus = corpus_builder.build_corpus(qa_dataset)
    
    # Display sample corpus document
    logger.info(f"\nSample corpus document:")
    sample_doc = corpus[0]
    logger.info(f"Doc ID: {sample_doc['doc_id']}")
    logger.info(f"Retrieval text: {sample_doc['retrieval_text']}")
    logger.info(f"Text length: {sample_doc['text_length']} chars")
    
    # Step 4: Save corpus
    logger.info("\n--- Saving Corpus ---")
    corpus_builder.save_corpus(corpus, CORPUS_FILE)
    
    logger.info("\n" + "=" * 80)
    logger.info("STEP 1 COMPLETED SUCCESSFULLY")
    logger.info(f"Corpus saved to: {CORPUS_FILE}")
    logger.info(f"Total documents: {len(corpus)}")
    logger.info("=" * 80)


if __name__ == "__main__":
    main()
