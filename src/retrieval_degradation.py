#!/usr/bin/env python3
"""
Retrieval Degradation Module
Controlled manipulation of retrieval quality for research experiments
"""
import random
import numpy as np
from typing import List, Dict, Any, Optional
from copy import deepcopy


class RetrievalDegradation:
    """
    Apply controlled degradation to retrieval results.
    
    Degradation strategies:
    1. Top-K Reduction: Reduce number of retrieved documents
    2. Random Document Injection: Insert random irrelevant documents
    3. Context Truncation: Truncate retrieved document texts
    4. Low Similarity Filtering: Remove low-scoring documents
    5. Noise Corpus: Inject completely random noise documents
    6. Rank Permutation: Shuffle top results
    """
    
    def __init__(self, noise_corpus: Optional[List[str]] = None, seed: int = 42):
        """
        Initialize degradation module.
        
        Args:
            noise_corpus: List of noise documents for injection
            seed: Random seed for reproducibility
        """
        self.noise_corpus = noise_corpus or []
        self.seed = seed
        random.seed(seed)
        np.random.seed(seed)
    
    def apply(
        self,
        results: List[Dict[str, Any]],
        strategy: str,
        **kwargs
    ) -> List[Dict[str, Any]]:
        """
        Apply a degradation strategy to retrieval results.
        
        Args:
            results: Original retrieval results
            strategy: Name of degradation strategy
            **kwargs: Strategy-specific parameters
            
        Returns:
            Degraded retrieval results
        """
        # Make a deep copy to avoid modifying original
        results = deepcopy(results)
        
        if strategy == "top_k_reduction":
            return self._top_k_reduction(results, **kwargs)
        elif strategy == "random_injection":
            return self._random_injection(results, **kwargs)
        elif strategy == "context_truncation":
            return self._context_truncation(results, **kwargs)
        elif strategy == "low_similarity_filter":
            return self._low_similarity_filter(results, **kwargs)
        elif strategy == "noise_corpus_injection":
            return self._noise_corpus_injection(results, **kwargs)
        elif strategy == "rank_permutation":
            return self._rank_permutation(results, **kwargs)
        elif strategy == "score_noise":
            return self._score_noise(results, **kwargs)
        elif strategy == "none" or strategy is None:
            return results
        else:
            raise ValueError(f"Unknown degradation strategy: {strategy}")
    
    def _top_k_reduction(self, results: List[Dict[str, Any]], k: int = 3) -> List[Dict[str, Any]]:
        """
        Reduce to top-k results.
        
        Args:
            results: Original results
            k: Number of results to keep
            
        Returns:
            Top-k results
        """
        return results[:k]
    
    def _random_injection(
        self,
        results: List[Dict[str, Any]],
        num_inject: int = 2,
        position: str = "random"
    ) -> List[Dict[str, Any]]:
        """
        Inject random irrelevant documents.
        
        Args:
            results: Original results
            num_inject: Number of random docs to inject
            position: Where to inject ("top", "random", "bottom")
            
        Returns:
            Results with injected docs
        """
        if not self.noise_corpus:
            print("⚠️  No noise corpus available for injection")
            return results
        
        # Generate random noise documents
        noise_docs = []
        for i in range(num_inject):
            noise_text = random.choice(self.noise_corpus)
            noise_docs.append({
                "id": f"noise_{i}",
                "score": random.uniform(0.3, 0.7),  # Medium similarity to seem plausible
                "text": noise_text,
                "is_noise": True
            })
        
        # Inject at specified position
        if position == "top":
            return noise_docs + results
        elif position == "bottom":
            return results + noise_docs
        else:  # random
            combined = results + noise_docs
            random.shuffle(combined)
            return combined
    
    def _context_truncation(
        self,
        results: List[Dict[str, Any]],
        max_length: int = 200,
        method: str = "prefix"
    ) -> List[Dict[str, Any]]:
        """
        Truncate document texts.
        
        Args:
            results: Original results
            max_length: Maximum character length
            method: Truncation method ("prefix", "suffix", "middle")
            
        Returns:
            Results with truncated texts
        """
        for result in results:
            text = result.get("text", "")
            
            if len(text) <= max_length:
                continue
            
            if method == "prefix":
                result["text"] = text[:max_length]
            elif method == "suffix":
                result["text"] = text[-max_length:]
            elif method == "middle":
                half = max_length // 2
                result["text"] = text[:half] + "..." + text[-half:]
            
            result["was_truncated"] = True
        
        return results
    
    def _low_similarity_filter(
        self,
        results: List[Dict[str, Any]],
        threshold: float = 0.5
    ) -> List[Dict[str, Any]]:
        """
        Remove results below similarity threshold.
        
        Args:
            results: Original results
            threshold: Minimum similarity score
            
        Returns:
            Filtered results
        """
        return [r for r in results if r.get("score", 0) >= threshold]
    
    def _noise_corpus_injection(
        self,
        results: List[Dict[str, Any]],
        noise_ratio: float = 0.3,
        replace: bool = False
    ) -> List[Dict[str, Any]]:
        """
        Inject noise corpus documents.
        
        Args:
            results: Original results
            noise_ratio: Ratio of noise documents (0.0 to 1.0)
            replace: If True, replace existing docs; if False, append
            
        Returns:
            Results with noise corpus
        """
        if not self.noise_corpus:
            print("⚠️  No noise corpus available")
            return results
        
        num_noise = int(len(results) * noise_ratio)
        
        noise_docs = []
        for i in range(num_noise):
            noise_text = random.choice(self.noise_corpus)
            noise_docs.append({
                "id": f"noise_corpus_{i}",
                "score": random.uniform(0.2, 0.6),
                "text": noise_text,
                "is_noise_corpus": True
            })
        
        if replace:
            # Replace bottom docs with noise
            return results[:-num_noise] + noise_docs
        else:
            # Append noise docs
            return results + noise_docs
    
    def _rank_permutation(
        self,
        results: List[Dict[str, Any]],
        permute_top_k: int = 5,
        swap_prob: float = 0.3
    ) -> List[Dict[str, Any]]:
        """
        Randomly permute ranks of top-k results.
        
        Args:
            results: Original results
            permute_top_k: How many top results to permute
            swap_prob: Probability of swapping each pair
            
        Returns:
            Permuted results
        """
        if len(results) < 2:
            return results
        
        top_k = min(permute_top_k, len(results))
        top_results = results[:top_k]
        rest_results = results[top_k:]
        
        # Perform random pairwise swaps
        for i in range(len(top_results) - 1):
            if random.random() < swap_prob:
                # Swap with a random position below
                j = random.randint(i + 1, len(top_results) - 1)
                top_results[i], top_results[j] = top_results[j], top_results[i]
        
        return top_results + rest_results
    
    def _score_noise(
        self,
        results: List[Dict[str, Any]],
        noise_std: float = 0.1
    ) -> List[Dict[str, Any]]:
        """
        Add Gaussian noise to similarity scores.
        
        Args:
            results: Original results
            noise_std: Standard deviation of Gaussian noise
            
        Returns:
            Results with noisy scores
        """
        for result in results:
            original_score = result.get("score", 0)
            noise = np.random.normal(0, noise_std)
            result["score"] = max(0.0, min(1.0, original_score + noise))
            result["original_score"] = original_score
        
        # Re-sort by new scores
        results.sort(key=lambda x: x["score"], reverse=True)
        
        return results
    
    def create_experiment_config(self) -> Dict[str, Dict[str, Any]]:
        """
        Generate a set of experiment configurations for degradation.
        
        Returns:
            Dictionary of experiment configs
        """
        configs = {
            "baseline": {
                "strategy": "none",
                "description": "No degradation (baseline)"
            },
            
            "top3": {
                "strategy": "top_k_reduction",
                "k": 3,
                "description": "Reduce to top-3 results"
            },
            
            "top1": {
                "strategy": "top_k_reduction",
                "k": 1,
                "description": "Reduce to top-1 result (single-doc RAG)"
            },
            
            "inject_2_random": {
                "strategy": "random_injection",
                "num_inject": 2,
                "position": "random",
                "description": "Inject 2 random noise documents"
            },
            
            "inject_2_top": {
                "strategy": "random_injection",
                "num_inject": 2,
                "position": "top",
                "description": "Inject 2 noise documents at top"
            },
            
            "truncate_200": {
                "strategy": "context_truncation",
                "max_length": 200,
                "method": "prefix",
                "description": "Truncate docs to 200 chars"
            },
            
            "truncate_100": {
                "strategy": "context_truncation",
                "max_length": 100,
                "method": "prefix",
                "description": "Truncate docs to 100 chars"
            },
            
            "filter_0.7": {
                "strategy": "low_similarity_filter",
                "threshold": 0.7,
                "description": "Filter out docs with score < 0.7"
            },
            
            "noise_30pct": {
                "strategy": "noise_corpus_injection",
                "noise_ratio": 0.3,
                "replace": False,
                "description": "Add 30% noise corpus docs"
            },
            
            "permute_top5": {
                "strategy": "rank_permutation",
                "permute_top_k": 5,
                "swap_prob": 0.5,
                "description": "Randomly permute top-5 ranks"
            },
            
            "score_noise_01": {
                "strategy": "score_noise",
                "noise_std": 0.1,
                "description": "Add Gaussian noise (σ=0.1) to scores"
            },
        }
        
        return configs


if __name__ == "__main__":
    # Example usage
    
    # Create sample retrieval results
    results = [
        {"id": "doc_1", "score": 0.95, "text": "Machine learning is a subset of AI." * 20},
        {"id": "doc_2", "score": 0.85, "text": "Deep learning uses neural networks." * 20},
        {"id": "doc_3", "score": 0.75, "text": "Natural language processing handles text." * 20},
        {"id": "doc_4", "score": 0.65, "text": "Computer vision processes images." * 20},
        {"id": "doc_5", "score": 0.55, "text": "Reinforcement learning learns from rewards." * 20},
    ]
    
    # Create noise corpus
    noise_corpus = [
        "The weather is nice today.",
        "I like pizza for dinner.",
        "The stock market fluctuates daily.",
        "Basketball is a popular sport.",
        "Mountains are beautiful in winter.",
    ]
    
    degrader = RetrievalDegradation(noise_corpus=noise_corpus)
    
    print("🔬 Testing Degradation Strategies\n")
    
    # Test different strategies
    strategies = [
        ("top_k_reduction", {"k": 3}),
        ("random_injection", {"num_inject": 2, "position": "top"}),
        ("context_truncation", {"max_length": 50}),
        ("low_similarity_filter", {"threshold": 0.7}),
    ]
    
    for strategy, params in strategies:
        print(f"\n📉 Strategy: {strategy}")
        print(f"   Parameters: {params}")
        
        degraded = degrader.apply(results, strategy, **params)
        print(f"   Results: {len(results)} → {len(degraded)} documents")
        
        if degraded:
            print(f"   Top result: {degraded[0]['id']} (score: {degraded[0]['score']:.2f})")
    
    # Show experiment configs
    print("\n\n📋 Available Experiment Configs:")
    configs = degrader.create_experiment_config()
    for name, config in configs.items():
        print(f"  • {name}: {config['description']}")
