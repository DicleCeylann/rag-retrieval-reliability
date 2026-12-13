#!/usr/bin/env python3
"""
Retrieval Feature Logger
Extracts and logs detailed retrieval features for research analysis
"""
import json
import numpy as np
from pathlib import Path
from typing import List, Dict, Any, Optional
from datetime import datetime


class RetrievalFeatureLogger:
    """
    Logs detailed retrieval features for each query.
    
    Features logged:
    - question_id: unique identifier
    - top1_score, top2_score, ..., top5_score: similarity scores
    - score_gap_12: difference between top1 and top2
    - score_gap_23: difference between top2 and top3
    - mean_top3_score: average of top 3 scores
    - mean_top5_score: average of top 5 scores
    - std_top5_score: standard deviation of top 5 scores
    - retrieved_doc_ids: list of retrieved document IDs
    - retrieved_doc_lengths: character lengths of retrieved docs
    - gold_doc_rank: rank of gold document (0-indexed, -1 if not found)
    - is_gold_in_top1, is_gold_in_top3, is_gold_in_top5: binary flags
    - retrieval_timestamp: when retrieval was performed
    """
    
    def __init__(self, output_dir: str = "results/retrieval_logs"):
        """
        Initialize the logger.
        
        Args:
            output_dir: Directory to save logs
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.logs = []
        
    def log_retrieval(
        self,
        question_id: str,
        question: str,
        retrieved_results: List[Dict[str, Any]],
        gold_doc_id: Optional[str] = None,
        k: int = 5
    ) -> Dict[str, Any]:
        """
        Log features for a single retrieval operation.
        
        Args:
            question_id: Unique identifier for the question
            question: The query text
            retrieved_results: List of dicts with 'id', 'score', 'text' keys
            gold_doc_id: Ground truth document ID (if available)
            k: Number of top results to consider
            
        Returns:
            Dictionary of extracted features
        """
        # Extract scores and metadata
        scores = [r.get('score', r.get('similarity_score', 0.0)) for r in retrieved_results[:k]]
        doc_ids = [r.get('id', r.get('doc_id', 'unknown')) for r in retrieved_results[:k]]
        doc_texts = [r.get('text', r.get('retrieval_text', '')) for r in retrieved_results[:k]]
        doc_lengths = [len(text) for text in doc_texts]
        
        # Pad scores if needed
        while len(scores) < k:
            scores.append(0.0)
            doc_ids.append(None)
            doc_lengths.append(0)
        
        # Calculate score features
        top_scores = {f"top{i+1}_score": float(scores[i]) for i in range(min(k, len(scores)))}
        
        score_gaps = {}
        if len(scores) >= 2:
            score_gaps["score_gap_12"] = float(scores[0] - scores[1])
        if len(scores) >= 3:
            score_gaps["score_gap_23"] = float(scores[1] - scores[2])
        
        valid_scores = [s for s in scores if s > 0]
        mean_top3 = float(np.mean(scores[:3])) if len(valid_scores) >= 3 else 0.0
        mean_top5 = float(np.mean(scores[:5])) if len(valid_scores) >= 5 else 0.0
        std_top5 = float(np.std(scores[:5])) if len(valid_scores) >= 5 else 0.0
        
        # Find gold document rank
        gold_doc_rank = -1
        if gold_doc_id:
            try:
                gold_doc_rank = doc_ids.index(gold_doc_id)
            except ValueError:
                # Gold doc not in retrieved results
                gold_doc_rank = -1
        
        # Binary flags
        is_gold_in_top1 = (gold_doc_rank == 0) if gold_doc_rank >= 0 else False
        is_gold_in_top3 = (0 <= gold_doc_rank < 3) if gold_doc_rank >= 0 else False
        is_gold_in_top5 = (0 <= gold_doc_rank < 5) if gold_doc_rank >= 0 else False
        
        # Compile features
        features = {
            "question_id": question_id,
            "question": question,
            "retrieval_timestamp": datetime.now().isoformat(),
            
            # Score features
            **top_scores,
            **score_gaps,
            "mean_top3_score": mean_top3,
            "mean_top5_score": mean_top5,
            "std_top5_score": std_top5,
            
            # Document features
            "retrieved_doc_ids": doc_ids,
            "retrieved_doc_lengths": doc_lengths,
            "mean_doc_length": float(np.mean([l for l in doc_lengths if l > 0])) if any(doc_lengths) else 0.0,
            
            # Gold document features
            "gold_doc_id": gold_doc_id,
            "gold_doc_rank": gold_doc_rank,
            "is_gold_in_top1": is_gold_in_top1,
            "is_gold_in_top3": is_gold_in_top3,
            "is_gold_in_top5": is_gold_in_top5,
        }
        
        self.logs.append(features)
        return features
    
    def save_logs(self, filename: str = "retrieval_features.jsonl"):
        """
        Save all logs to a JSONL file (one JSON per line).
        
        Args:
            filename: Output filename
        """
        output_path = self.output_dir / filename
        
        with open(output_path, 'w', encoding='utf-8') as f:
            for log in self.logs:
                f.write(json.dumps(log, ensure_ascii=False) + '\n')
        
        print(f"✓ Saved {len(self.logs)} retrieval logs to {output_path}")
        
        # Also save summary statistics
        self._save_summary()
    
    def _save_summary(self):
        """Save summary statistics of logged features."""
        if not self.logs:
            return
        
        summary = {
            "total_queries": len(self.logs),
            "timestamp": datetime.now().isoformat(),
            
            # Score statistics
            "score_stats": {
                "mean_top1_score": float(np.mean([log["top1_score"] for log in self.logs])),
                "mean_top2_score": float(np.mean([log["top2_score"] for log in self.logs])),
                "mean_score_gap_12": float(np.mean([log.get("score_gap_12", 0) for log in self.logs])),
                "mean_top3_score": float(np.mean([log["mean_top3_score"] for log in self.logs])),
                "mean_top5_score": float(np.mean([log["mean_top5_score"] for log in self.logs])),
            },
            
            # Gold document statistics
            "gold_stats": {
                "hit_at_1": float(np.mean([log["is_gold_in_top1"] for log in self.logs])),
                "hit_at_3": float(np.mean([log["is_gold_in_top3"] for log in self.logs])),
                "hit_at_5": float(np.mean([log["is_gold_in_top5"] for log in self.logs])),
                "mean_gold_rank": float(np.mean([log["gold_doc_rank"] for log in self.logs if log["gold_doc_rank"] >= 0])),
            },
            
            # Document length statistics
            "doc_length_stats": {
                "mean_doc_length": float(np.mean([log["mean_doc_length"] for log in self.logs])),
                "std_doc_length": float(np.std([log["mean_doc_length"] for log in self.logs])),
            }
        }
        
        summary_path = self.output_dir / "retrieval_summary.json"
        with open(summary_path, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        
        print(f"✓ Saved summary statistics to {summary_path}")
    
    def load_logs(self, filename: str = "retrieval_features.jsonl") -> List[Dict[str, Any]]:
        """
        Load logs from a JSONL file.
        
        Args:
            filename: Input filename
            
        Returns:
            List of log dictionaries
        """
        input_path = self.output_dir / filename
        
        if not input_path.exists():
            print(f"⚠️  Log file not found: {input_path}")
            return []
        
        logs = []
        with open(input_path, 'r', encoding='utf-8') as f:
            for line in f:
                logs.append(json.loads(line))
        
        print(f"✓ Loaded {len(logs)} retrieval logs from {input_path}")
        return logs
    
    def clear(self):
        """Clear all logs from memory."""
        self.logs = []


if __name__ == "__main__":
    # Example usage
    logger = RetrievalFeatureLogger()
    
    # Simulate retrieval results
    retrieved = [
        {"id": "doc_1", "score": 0.95, "text": "This is the correct answer."},
        {"id": "doc_2", "score": 0.75, "text": "This is somewhat related."},
        {"id": "doc_3", "score": 0.60, "text": "This is less related."},
        {"id": "doc_4", "score": 0.45, "text": "This is barely related."},
        {"id": "doc_5", "score": 0.30, "text": "This is unrelated."},
    ]
    
    features = logger.log_retrieval(
        question_id="q_001",
        question="What is machine learning?",
        retrieved_results=retrieved,
        gold_doc_id="doc_1",
        k=5
    )
    
    print("\n📊 Extracted Features:")
    for key, value in features.items():
        if not key.startswith("retrieved_doc"):
            print(f"  {key}: {value}")
    
    logger.save_logs()
