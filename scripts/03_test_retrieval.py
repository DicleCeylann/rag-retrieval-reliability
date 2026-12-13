"""
Step 3: Test Retrieval
Interactive retrieval testing and evaluation with feature logging
"""
import sys
import logging
import json
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import *
from src.utils import setup_logging, ensure_dir, save_json
from src.corpus_builder import CorpusBuilder
from src.retrieval_engine import RetrievalEngine
from src.evaluation import RetrievalEvaluator
from src.retrieval_logger import RetrievalFeatureLogger


def test_sample_queries(retrieval_engine, corpus, n_samples=5, enable_logging=True):
    """Test retrieval with sample queries and optional feature logging"""
    logger = logging.getLogger(__name__)
    
    # Initialize feature logger if enabled
    feature_logger = None
    if enable_logging:
        feature_logger = RetrievalFeatureLogger(output_dir="results/retrieval_logs")
        logger.info("✓ Feature logging enabled")
    
    logger.info("\n--- Testing Sample Queries ---")
    
    # Select random samples
    import random
    random.seed(RANDOM_SEED)
    samples = random.sample(corpus, min(n_samples, len(corpus)))
    
    for i, sample in enumerate(samples, 1):
        logger.info(f"\n{'='*60}")
        logger.info(f"SAMPLE QUERY {i}/{n_samples}")
        logger.info(f"{'='*60}")
        logger.info(f"Question ID: {sample['question_id']}")
        logger.info(f"Question: {sample['question']}")
        logger.info(f"Gold Answer: {sample.get('answer', sample.get('gold_answer', 'N/A'))}")
        
        # Retrieve
        retrieved = retrieval_engine.retrieve(
            query=sample['question'],
            k=TOP_K_RETRIEVAL
        )
        
        # Log features if enabled
        if feature_logger:
            feature_logger.log_retrieval(
                question_id=sample['question_id'],
                question=sample['question'],
                retrieved_results=retrieved,
                gold_doc_id=sample['question_id'],
                k=TOP_K_RETRIEVAL
            )
        
        # Check if gold document is in top-k
        gold_in_topk = any(doc['doc_id'] == sample['question_id'] for doc in retrieved)
        if gold_in_topk:
            gold_rank = [doc['doc_id'] for doc in retrieved].index(sample['question_id']) + 1
            logger.info(f"✓ Gold document found at rank {gold_rank}")
        else:
            logger.info(f"✗ Gold document NOT in top-{TOP_K_RETRIEVAL}")
        
        logger.info(f"\nTop-{TOP_K_RETRIEVAL} Retrieved:")
        for doc in retrieved:
            is_gold = "⭐ GOLD" if doc['doc_id'] == sample['question_id'] else ""
            logger.info(f"  Rank {doc['rank']}: {doc['doc_id']} (score: {doc['similarity_score']:.4f}) {is_gold}")
            logger.info(f"    Answer: {doc.get('answer', doc.get('gold_answer', 'N/A'))}")


def evaluate_full_corpus(retrieval_engine, corpus):
    """Evaluate retrieval on full corpus"""
    logger = logging.getLogger(__name__)
    
    logger.info("\n" + "=" * 80)
    logger.info("FULL CORPUS EVALUATION")
    logger.info("=" * 80)
    
    # Prepare queries (use questions from corpus)
    queries = [
        {
            'question_id': doc['question_id'],
            'question': doc['question'],
            'gold_answer': doc.get('answer', doc.get('gold_answer', 'N/A'))
        }
        for doc in corpus
    ]
    
    logger.info(f"\nEvaluating {len(queries)} queries...")
    
    # Batch retrieval
    all_retrieved = retrieval_engine.batch_retrieve(
        queries=[q['question'] for q in queries],
        k=TOP_K_RETRIEVAL
    )
    
    # Evaluate
    evaluator = RetrievalEvaluator()
    
    # Retrieval metrics
    logger.info("\n--- Retrieval Quality Metrics ---")
    metrics = evaluator.evaluate_batch(
        queries=queries,
        all_retrieved_docs=all_retrieved,
        k_values=[1, 3, 5]
    )
    
    logger.info(f"\nResults:")
    logger.info(f"  MRR: {metrics['MRR']:.4f}")
    logger.info(f"  Hit@1: {metrics['Hit@1']:.4f}")
    logger.info(f"  Hit@3: {metrics['Hit@3']:.4f}")
    logger.info(f"  Hit@5: {metrics['Hit@5']:.4f}")
    if metrics['avg_rank']:
        logger.info(f"  Average Rank: {metrics['avg_rank']:.2f}")
        logger.info(f"  Median Rank: {metrics['median_rank']:.2f}")
    
    # Score analysis
    logger.info("\n--- Score Distribution Analysis ---")
    score_stats = evaluator.analyze_retrieval_quality(all_retrieved)
    
    logger.info(f"\nAll Scores:")
    logger.info(f"  Mean: {score_stats['all_scores']['mean']:.4f}")
    logger.info(f"  Std: {score_stats['all_scores']['std']:.4f}")
    logger.info(f"  Min: {score_stats['all_scores']['min']:.4f}")
    logger.info(f"  Max: {score_stats['all_scores']['max']:.4f}")
    
    logger.info(f"\nTop-1 Scores:")
    logger.info(f"  Mean: {score_stats['top1_scores']['mean']:.4f}")
    logger.info(f"  Std: {score_stats['top1_scores']['std']:.4f}")
    
    logger.info(f"\nScore Gaps (Top1 - Top2):")
    logger.info(f"  Mean: {score_stats['score_gaps']['mean']:.4f}")
    logger.info(f"  Std: {score_stats['score_gaps']['std']:.4f}")
    
    # Save results
    results = {
        'metrics': metrics,
        'score_statistics': score_stats,
        'config': {
            'embedding_model': EMBEDDING_MODEL,
            'top_k': TOP_K_RETRIEVAL,
            'corpus_format': CORPUS_FORMAT,
            'normalize_embeddings': NORMALIZE_EMBEDDINGS
        }
    }
    
    ensure_dir(RESULTS_DIR)
    results_file = Path(RESULTS_DIR) / "retrieval_evaluation.json"
    save_json(results, results_file)
    logger.info(f"\nResults saved to: {results_file}")
    
    return results


def main():
    # Setup logging
    ensure_dir(LOGS_DIR)
    setup_logging(log_dir=LOGS_DIR, log_level=LOG_LEVEL)
    
    logger = logging.getLogger(__name__)
    logger.info("=" * 80)
    logger.info("STEP 3: RETRIEVAL TESTING AND EVALUATION")
    logger.info("=" * 80)
    
    # Load corpus
    logger.info("\n--- Loading Corpus ---")
    corpus = CorpusBuilder.load_corpus(CORPUS_FILE)
    
    # Initialize retrieval engine
    logger.info("\n--- Loading Retrieval Engine ---")
    retrieval_engine = RetrievalEngine(
        model_name=EMBEDDING_MODEL,
        normalize_embeddings=NORMALIZE_EMBEDDINGS
    )
    
    # Load index
    logger.info("Loading FAISS index...")
    retrieval_engine.load_index(FAISS_INDEX_FILE, corpus)
    
    # Test with sample queries
    test_sample_queries(retrieval_engine, corpus, n_samples=5)
    
    # Full evaluation
    results = evaluate_full_corpus(retrieval_engine, corpus)
    
    logger.info("\n" + "=" * 80)
    logger.info("STEP 3 COMPLETED SUCCESSFULLY")
    logger.info("=" * 80)


if __name__ == "__main__":
    main()
