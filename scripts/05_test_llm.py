#!/usr/bin/env python3
"""
Step 5: Test LLM Generation
Test Mistral-7B with retrieved contexts
"""
import sys
import json
import random
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import *
from src.llm_generator import LLMGenerator
from src.retrieval_engine import RetrievalEngine
from src.corpus_builder import CorpusBuilder


def test_llm_with_retrieval(n_samples=5):
    """Test LLM with actual retrieval results"""
    
    print("=" * 80)
    print("STEP 5: LLM GENERATION TEST")
    print("=" * 80)
    
    # Load corpus
    print("\n📂 Loading corpus...")
    corpus = CorpusBuilder.load_corpus(CORPUS_FILE)
    print(f"✓ Loaded {len(corpus)} documents")
    
    # Initialize retrieval engine
    print("\n🔍 Loading retrieval engine...")
    retrieval_engine = RetrievalEngine(
        model_name=EMBEDDING_MODEL,
        normalize_embeddings=NORMALIZE_EMBEDDINGS
    )
    retrieval_engine.load_index(FAISS_INDEX_FILE, corpus)
    print("✓ Retrieval engine ready")
    
    # Initialize LLM
    print(f"\n🤖 Loading LLM: {LLM_MODEL}...")
    print("⚠️  This may take a few minutes...")
    generator = LLMGenerator(
        model_name=LLM_MODEL,
        device=LLM_DEVICE,
        max_length=LLM_MAX_LENGTH,
        temperature=LLM_TEMPERATURE,
        top_p=LLM_TOP_P,
        do_sample=LLM_DO_SAMPLE
    )
    print("✓ LLM ready")
    
    # Select random samples
    print(f"\n🎲 Selecting {n_samples} random questions...")
    random.seed(RANDOM_SEED)
    samples = random.sample(corpus, min(n_samples, len(corpus)))
    
    # Test each sample
    results = []
    
    for i, sample in enumerate(samples, 1):
        print("\n" + "=" * 80)
        print(f"TEST {i}/{n_samples}")
        print("=" * 80)
        
        question = sample['question']
        gold_answer = sample.get('answer', sample.get('gold_answer', 'N/A'))
        
        print(f"\n📝 Question: {question}")
        print(f"✅ Gold Answer: {gold_answer}")
        
        # Retrieve contexts
        print(f"\n🔍 Retrieving top-{TOP_K_RETRIEVAL} contexts...")
        retrieved = retrieval_engine.retrieve(question, k=TOP_K_RETRIEVAL)
        
        print(f"   Top-1: {retrieved[0]['doc_id']} (score: {retrieved[0]['similarity_score']:.4f})")
        
        # Generate answer
        print(f"\n🤖 Generating answer with LLM...")
        result = generator.generate_answer(
            question=question,
            retrieved_contexts=retrieved,
            return_confidence=True
        )
        
        generated_answer = result['answer']
        confidence = result['confidence']
        
        print(f"   Generated: {generated_answer}")
        print(f"   Confidence: {confidence:.3f}")
        
        # Evaluate
        print(f"\n📊 Evaluation:")
        eval_result = generator.evaluate_answer(generated_answer, gold_answer)
        
        print(f"   Exact Match: {'✓' if eval_result['exact_match'] else '✗'} {eval_result['exact_match']}")
        print(f"   Contains: {'✓' if eval_result['contains'] else '✗'} {eval_result['contains']}")
        print(f"   Token F1: {eval_result['token_f1']:.3f}")
        
        # Store result
        results.append({
            'question_id': sample['question_id'],
            'question': question,
            'gold_answer': gold_answer,
            'generated_answer': generated_answer,
            'confidence': confidence,
            'retrieval_rank': 1 if retrieved[0]['doc_id'] == sample['question_id'] else -1,
            'retrieval_score': retrieved[0]['similarity_score'],
            'exact_match': eval_result['exact_match'],
            'contains': eval_result['contains'],
            'token_f1': eval_result['token_f1']
        })
    
    # Summary
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    
    exact_matches = sum(r['exact_match'] for r in results)
    contains_matches = sum(r['contains'] for r in results)
    avg_f1 = sum(r['token_f1'] for r in results) / len(results)
    avg_confidence = sum(r['confidence'] for r in results) / len(results)
    
    print(f"\n📊 LLM Performance:")
    print(f"   Exact Match: {exact_matches}/{n_samples} ({exact_matches/n_samples*100:.1f}%)")
    print(f"   Contains: {contains_matches}/{n_samples} ({contains_matches/n_samples*100:.1f}%)")
    print(f"   Avg Token F1: {avg_f1:.3f}")
    print(f"   Avg Confidence: {avg_confidence:.3f}")
    
    # Save results
    output_file = Path(RESULTS_DIR) / "llm_test_results.json"
    output_file.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_file, 'w') as f:
        json.dump({
            'config': {
                'llm_model': LLM_MODEL,
                'embedding_model': EMBEDDING_MODEL,
                'top_k': TOP_K_RETRIEVAL,
                'temperature': LLM_TEMPERATURE
            },
            'summary': {
                'n_samples': n_samples,
                'exact_match_rate': exact_matches / n_samples,
                'contains_rate': contains_matches / n_samples,
                'avg_token_f1': avg_f1,
                'avg_confidence': avg_confidence
            },
            'results': results
        }, f, indent=2)
    
    print(f"\n💾 Results saved to: {output_file}")
    
    print("\n" + "=" * 80)
    print("✅ STEP 5 COMPLETED!")
    print("=" * 80)
    
    return results


def main():
    try:
        results = test_llm_with_retrieval(n_samples=5)
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
