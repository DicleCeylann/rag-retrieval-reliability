"""
Main Run Script
Complete pipeline: data processing -> indexing -> evaluation -> visualization
"""
import sys
import subprocess
import logging
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import LOGS_DIR
from src.utils import setup_logging, ensure_dir


def run_script(script_name: str, description: str):
    """Run a Python script and check for errors"""
    logger = logging.getLogger(__name__)
    
    logger.info("\n" + "=" * 80)
    logger.info(f"RUNNING: {description}")
    logger.info("=" * 80)
    
    result = subprocess.run(
        [sys.executable, script_name],
        capture_output=False,
        text=True
    )
    
    if result.returncode != 0:
        logger.error(f"❌ {script_name} failed with exit code {result.returncode}")
        return False
    
    logger.info(f"✓ {script_name} completed successfully")
    return True


def main():
    # Setup logging
    ensure_dir(LOGS_DIR)
    setup_logging(log_dir=LOGS_DIR, log_level="INFO")
    
    logger = logging.getLogger(__name__)
    
    logger.info("\n" + "=" * 80)
    logger.info("RAG CALIBRATION RESEARCH SYSTEM - FULL PIPELINE")
    logger.info("=" * 80)
    
    # Pipeline steps
    scripts_dir = Path(__file__).parent
    steps = [
        ("01_build_corpus.py", "Data Processing and Corpus Building"),
        ("02_build_index.py", "Embedding Generation and FAISS Indexing"),
        ("03_test_retrieval.py", "Retrieval Testing and Evaluation"),
        ("04_visualize.py", "Results Visualization")
    ]
    
    # Run each step
    for script, description in steps:
        success = run_script(str(scripts_dir / script), description)
        if not success:
            logger.error("\n❌ Pipeline failed. Please check the errors above.")
            return
    
    # Success summary
    logger.info("\n" + "=" * 80)
    logger.info("✓ FULL PIPELINE COMPLETED SUCCESSFULLY!")
    logger.info("=" * 80)
    
    logger.info("\nGenerated Files:")
    logger.info("  Data:")
    logger.info("    - data/processed/corpus.json")
    logger.info("    - data/processed/embeddings.npy")
    logger.info("    - data/processed/faiss_index.bin")
    logger.info("\n  Results:")
    logger.info("    - results/retrieval_evaluation.json")
    logger.info("\n  Visualizations:")
    logger.info("    - results/visualizations/*.png")
    logger.info("\n  Logs:")
    logger.info("    - logs/experiment_*.log")
    
    logger.info("\nNext Steps:")
    logger.info("  1. Review visualizations in results/visualizations/")
    logger.info("  2. Review the experiment scripts and their evaluation outputs")
    logger.info("  3. Run generation experiments with scripts/05_test_llm.py")


if __name__ == "__main__":
    main()
