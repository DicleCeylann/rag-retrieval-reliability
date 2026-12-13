"""
Evaluation Module
Metrics for retrieval quality assessment
"""
import numpy as np
import logging
from typing import List, Dict, Tuple
from collections import defaultdict

logger = logging.getLogger(__name__)


class RetrievalEvaluator:
    """
    Evaluates retrieval quality using standard IR metrics
    """
    
    def __init__(self):
        self.results = []
    
    def evaluate_single_query(self, 
                              query_id: str,
                              gold_doc_id: str,
                              retrieved_docs: List[Dict],
                              k_values: List[int] = [1, 3, 5]) -> Dict:
        """
        Evaluate retrieval for a single query
        
        Args:
            query_id: Query identifier
            gold_doc_id: Ground truth document ID
            retrieved_docs: List of retrieved documents with rank and doc_id
            k_values: k values for Hit@k metric
            
        Returns:
            Dictionary with evaluation metrics
        """
        retrieved_ids = [doc['doc_id'] for doc in retrieved_docs]
        
        # Check if gold document is retrieved
        if gold_doc_id in retrieved_ids:
            gold_rank = retrieved_ids.index(gold_doc_id) + 1
            is_retrieved = True
        else:
            gold_rank = None
            is_retrieved = False
        
        # Calculate metrics
        metrics = {
            'query_id': query_id,
            'is_retrieved': is_retrieved,
            'gold_rank': gold_rank,
            'reciprocal_rank': 1.0 / gold_rank if gold_rank else 0.0
        }
        
        # Hit@k for different k values
        for k in k_values:
            metrics[f'hit@{k}'] = int(is_retrieved and gold_rank <= k)
        
        return metrics
    
    def evaluate_batch(self,
                       queries: List[Dict],
                       all_retrieved_docs: List[List[Dict]],
                       k_values: List[int] = [1, 3, 5]) -> Dict:
        """
        Evaluate retrieval for multiple queries
        
        Args:
            queries: List of query dicts with question_id, gold_answer
            all_retrieved_docs: List of retrieval results per query
            k_values: k values for Hit@k metric
            
        Returns:
            Aggregated metrics dictionary
        """
        logger.info(f"Evaluating {len(queries)} queries")
        
        query_results = []
        
        for query, retrieved_docs in zip(queries, all_retrieved_docs):
            # For QA corpus, the gold document has same ID as question
            gold_doc_id = query['question_id']
            
            metrics = self.evaluate_single_query(
                query_id=query['question_id'],
                gold_doc_id=gold_doc_id,
                retrieved_docs=retrieved_docs,
                k_values=k_values
            )
            
            query_results.append(metrics)
        
        # Aggregate metrics
        aggregated = self._aggregate_metrics(query_results, k_values)
        
        return aggregated
    
    def _aggregate_metrics(self, 
                          query_results: List[Dict],
                          k_values: List[int]) -> Dict:
        """Aggregate metrics across queries"""
        
        n_queries = len(query_results)
        
        # Calculate averages
        avg_metrics = {
            'n_queries': n_queries,
            'retrieval_rate': sum(r['is_retrieved'] for r in query_results) / n_queries,
        }
        
        # MRR (Mean Reciprocal Rank)
        mrr = np.mean([r['reciprocal_rank'] for r in query_results])
        avg_metrics['MRR'] = mrr
        
        # Hit@k
        for k in k_values:
            hit_k = np.mean([r[f'hit@{k}'] for r in query_results])
            avg_metrics[f'Hit@{k}'] = hit_k
        
        # Average rank (for retrieved documents only)
        retrieved_ranks = [r['gold_rank'] for r in query_results if r['gold_rank']]
        if retrieved_ranks:
            avg_metrics['avg_rank'] = np.mean(retrieved_ranks)
            avg_metrics['median_rank'] = np.median(retrieved_ranks)
        else:
            avg_metrics['avg_rank'] = None
            avg_metrics['median_rank'] = None
        
        logger.info(f"MRR: {mrr:.4f}")
        for k in k_values:
            logger.info(f"Hit@{k}: {avg_metrics[f'Hit@{k}']:.4f}")
        
        return avg_metrics
    
    def analyze_retrieval_quality(self, 
                                  all_retrieved_docs: List[List[Dict]]) -> Dict:
        """
        Analyze retrieval score distributions
        
        Args:
            all_retrieved_docs: List of retrieval results per query
            
        Returns:
            Statistics about retrieval scores
        """
        all_scores = []
        top1_scores = []
        score_gaps = []
        
        for retrieved_docs in all_retrieved_docs:
            if not retrieved_docs:
                continue
            
            scores = [doc['similarity_score'] for doc in retrieved_docs]
            all_scores.extend(scores)
            top1_scores.append(scores[0])
            
            if len(scores) > 1:
                score_gaps.append(scores[0] - scores[1])
        
        stats = {
            'all_scores': {
                'mean': np.mean(all_scores),
                'std': np.std(all_scores),
                'min': np.min(all_scores),
                'max': np.max(all_scores),
                'median': np.median(all_scores)
            },
            'top1_scores': {
                'mean': np.mean(top1_scores),
                'std': np.std(top1_scores),
                'min': np.min(top1_scores),
                'max': np.max(top1_scores)
            },
            'score_gaps': {
                'mean': np.mean(score_gaps),
                'std': np.std(score_gaps),
                'min': np.min(score_gaps),
                'max': np.max(score_gaps)
            }
        }
        
        logger.info(f"Top-1 score mean: {stats['top1_scores']['mean']:.4f}")
        logger.info(f"Score gap (top1-top2) mean: {stats['score_gaps']['mean']:.4f}")
        
        return stats
