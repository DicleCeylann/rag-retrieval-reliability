#!/usr/bin/env python3
"""
Retrieval Experiment Runner
Systematic experiment execution with degradation scenarios
"""
import sys
import json
import pandas as pd
from pathlib import Path
from typing import Dict, Any, List, Optional
from datetime import datetime

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.retrieval_engine import RetrievalEngine
from src.retrieval_logger import RetrievalFeatureLogger
from src.retrieval_degradation import RetrievalDegradation
from config import EMBEDDING_MODEL


class RetrievalExperimentRunner:
    """
    Run systematic retrieval experiments with different degradation scenarios.
    """
    
    def __init__(
        self,
        corpus_path: str = "results/corpus.json",
        index_path: str = "results/faiss_index",
        output_dir: str = "results/experiments",
        model_name: str = EMBEDDING_MODEL
    ):
        """
        Initialize experiment runner.
        
        Args:
            corpus_path: Path to corpus JSON
            index_path: Path to FAISS index
            output_dir: Directory for experiment outputs
            model_name: Sentence transformer model name
        """
        self.corpus_path = Path(corpus_path)
        self.index_path = Path(index_path)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize retrieval engine
        print("🔧 Initializing retrieval engine...")
        self.engine = RetrievalEngine(model_name=model_name)
        
        if not self.corpus_path.exists():
            raise FileNotFoundError(f"Corpus not found: {self.corpus_path}")
        
        self.engine.load_corpus(str(self.corpus_path))
        
        if self.index_path.exists():
            self.engine.load_index(str(self.index_path))
        else:
            print("⚠️  Index not found, building from scratch...")
            self.engine.build_index(self.engine.corpus)
        
        print(f"✓ Loaded corpus with {len(self.engine.corpus)} documents")
        
        # Initialize degradation module
        self.degrader = RetrievalDegradation(
            noise_corpus=self._build_noise_corpus()
        )
    
    def _build_noise_corpus(self) -> List[str]:
        """
        Build a noise corpus from the main corpus (for injection experiments).
        
        Returns:
            List of noise text samples
        """
        if not self.engine.corpus:
            return []
        
        # Sample random texts from corpus
        import random
        random.seed(42)
        
        corpus_texts = [doc.get("retrieval_text", "") for doc in self.engine.corpus]
        noise_corpus = random.sample(corpus_texts, min(100, len(corpus_texts)))
        
        return noise_corpus
    
    def run_single_experiment(
        self,
        queries: List[Dict[str, Any]],
        degradation_config: Dict[str, Any],
        experiment_name: str,
        k: int = 5
    ) -> Dict[str, Any]:
        """
        Run a single experiment with a specific degradation config.
        
        Args:
            queries: List of query dicts with 'id', 'question', 'gold_doc_id'
            degradation_config: Degradation parameters
            experiment_name: Name for this experiment
            k: Number of docs to retrieve
            
        Returns:
            Experiment results and metrics
        """
        print(f"\n🔬 Running experiment: {experiment_name}")
        print(f"   Description: {degradation_config.get('description', 'N/A')}")
        print(f"   Strategy: {degradation_config.get('strategy', 'none')}")
        
        # Initialize logger
        logger = RetrievalFeatureLogger(
            output_dir=str(self.output_dir / experiment_name)
        )
        
        # Retrieve and degrade for each query
        all_results = []
        
        for query in queries:
            question_id = query.get("id", query.get("question_id", "unknown"))
            question = query.get("question", "")
            gold_doc_id = query.get("gold_doc_id")
            
            # Retrieve
            retrieved = self.engine.retrieve(question, k=k)
            
            # Apply degradation
            strategy = degradation_config.get("strategy", "none")
            params = {k: v for k, v in degradation_config.items() 
                     if k not in ["strategy", "description"]}
            
            degraded = self.degrader.apply(retrieved, strategy, **params)
            
            # Log features
            features = logger.log_retrieval(
                question_id=question_id,
                question=question,
                retrieved_results=degraded,
                gold_doc_id=gold_doc_id,
                k=k
            )
            
            all_results.append({
                "question_id": question_id,
                "gold_doc_id": gold_doc_id,
                "retrieved": [r["id"] for r in degraded],
                "features": features
            })
        
        # Save logs
        logger.save_logs(filename="retrieval_features.jsonl")
        
        # Calculate metrics
        metrics = self._calculate_metrics(all_results, k)
        
        # Save experiment metadata
        experiment_metadata = {
            "experiment_name": experiment_name,
            "timestamp": datetime.now().isoformat(),
            "degradation_config": degradation_config,
            "num_queries": len(queries),
            "k": k,
            "metrics": metrics
        }
        
        metadata_path = self.output_dir / experiment_name / "experiment_metadata.json"
        with open(metadata_path, 'w') as f:
            json.dump(experiment_metadata, f, indent=2)
        
        print(f"✓ Completed experiment: {experiment_name}")
        print(f"   Hit@1: {metrics['hit_at_1']:.3f}")
        print(f"   Hit@3: {metrics['hit_at_3']:.3f}")
        print(f"   Hit@5: {metrics['hit_at_5']:.3f}")
        print(f"   MRR: {metrics['mrr']:.3f}")
        
        return experiment_metadata
    
    def _calculate_metrics(self, results: List[Dict[str, Any]], k: int) -> Dict[str, float]:
        """
        Calculate retrieval metrics from results.
        
        Args:
            results: List of result dictionaries
            k: Number of retrieved docs
            
        Returns:
            Dictionary of metrics
        """
        hit_at_1 = 0
        hit_at_3 = 0
        hit_at_5 = 0
        reciprocal_ranks = []
        
        for result in results:
            gold_id = result["gold_doc_id"]
            retrieved_ids = result["retrieved"]
            
            if not gold_id:
                continue
            
            # Find rank of gold doc
            try:
                rank = retrieved_ids.index(gold_id)
                
                if rank == 0:
                    hit_at_1 += 1
                if rank < 3:
                    hit_at_3 += 1
                if rank < 5:
                    hit_at_5 += 1
                
                reciprocal_ranks.append(1 / (rank + 1))
            except ValueError:
                reciprocal_ranks.append(0)
        
        n = len([r for r in results if r["gold_doc_id"]])
        
        return {
            "hit_at_1": hit_at_1 / n if n > 0 else 0,
            "hit_at_3": hit_at_3 / n if n > 0 else 0,
            "hit_at_5": hit_at_5 / n if n > 0 else 0,
            "mrr": sum(reciprocal_ranks) / n if n > 0 else 0,
            "num_queries": n
        }
    
    def run_all_experiments(
        self,
        queries: List[Dict[str, Any]],
        k: int = 5,
        experiments: Optional[List[str]] = None
    ) -> pd.DataFrame:
        """
        Run all predefined experiments.
        
        Args:
            queries: List of query dictionaries
            k: Number of documents to retrieve
            experiments: List of experiment names to run (None = all)
            
        Returns:
            DataFrame with all experiment results
        """
        # Get all experiment configs
        all_configs = self.degrader.create_experiment_config()
        
        # Filter if needed
        if experiments:
            all_configs = {name: cfg for name, cfg in all_configs.items() 
                          if name in experiments}
        
        print(f"\n🚀 Running {len(all_configs)} experiments...")
        
        # Run each experiment
        results = []
        for exp_name, config in all_configs.items():
            try:
                exp_result = self.run_single_experiment(
                    queries=queries,
                    degradation_config=config,
                    experiment_name=exp_name,
                    k=k
                )
                results.append(exp_result)
            except Exception as e:
                import traceback
                print(f"❌ Error in experiment {exp_name}: {e}")
                traceback.print_exc()
        
        # Create summary dataframe
        summary_df = pd.DataFrame([
            {
                "experiment": r["experiment_name"],
                "description": r["degradation_config"]["description"],
                "strategy": r["degradation_config"]["strategy"],
                "hit@1": r["metrics"]["hit_at_1"],
                "hit@3": r["metrics"]["hit_at_3"],
                "hit@5": r["metrics"]["hit_at_5"],
                "mrr": r["metrics"]["mrr"],
                "num_queries": r["metrics"]["num_queries"]
            }
            for r in results
        ])
        
        # Save summary
        summary_path = self.output_dir / "experiment_summary.csv"
        summary_df.to_csv(summary_path, index=False)
        
        print(f"\n✅ Completed all experiments!")
        print(f"   Summary saved to: {summary_path}")
        print(f"\n📊 Summary:\n")
        print(summary_df.to_string(index=False))
        
        return summary_df


def load_queries_from_excel(excel_path: str = "data.xlsx") -> List[Dict[str, Any]]:
    """
    Load queries from Excel file.
    
    Args:
        excel_path: Path to Excel file
        
    Returns:
        List of query dictionaries
    """
    df = pd.read_excel(excel_path)
    
    # Handle different column names
    question_col = "question" if "question" in df.columns else "Soru"
    answer_col = "answer" if "answer" in df.columns else "Cevap"
    article_col = "article" if "article" in df.columns else df.columns[0]
    
    queries = []
    for idx, row in df.iterrows():
        queries.append({
            "id": f"q_{idx}",
            "question_id": f"Q{idx:04d}",  # Match corpus doc_id format
            "question": row.get(question_col, ""),
            "gold_doc_id": f"Q{idx:04d}"  # Match corpus doc_id format (Q0000, Q0001, etc.)
        })
    
    return queries


if __name__ == "__main__":
    import sys
    
    # Load queries
    print("📂 Loading queries from data.xlsx...")
    queries = load_queries_from_excel("data.xlsx")
    print(f"✓ Loaded {len(queries)} queries")
    
    # Initialize runner
    runner = RetrievalExperimentRunner()
    
    # Run experiments
    if len(sys.argv) > 1:
        # Run specific experiments
        exp_names = sys.argv[1:]
        print(f"Running selected experiments: {exp_names}")
        runner.run_all_experiments(queries, k=5, experiments=exp_names)
    else:
        # Run all experiments
        runner.run_all_experiments(queries, k=5)
