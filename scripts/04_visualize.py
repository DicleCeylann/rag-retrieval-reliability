"""
Step 4: Create Visualizations
Generate plots and dashboards from evaluation results
"""
import sys
import logging
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import *
from src.utils import setup_logging, ensure_dir
from src.visualization import plot_retrieval_scores


def main():
    # Setup logging
    ensure_dir(LOGS_DIR)
    setup_logging(log_dir=LOGS_DIR, log_level=LOG_LEVEL)
    
    logger = logging.getLogger(__name__)
    logger.info("=" * 80)
    logger.info("STEP 4: VISUALIZATION")
    logger.info("=" * 80)
    
    # Check if results exist
    results_file = Path(RESULTS_DIR) / "retrieval_evaluation.json"
    
    if not results_file.exists():
        logger.error(f"Results file not found: {results_file}")
        logger.error("Please run 03_test_retrieval.py first")
        return
    
    logger.info(f"\nLoading results from: {results_file}")
    
    # Create visualizations
    logger.info("\nGenerating visualizations...")
    
    viz_dir = Path(RESULTS_DIR) / "visualizations"
    plot_retrieval_scores(str(results_file), str(viz_dir))
    
    logger.info("\n" + "=" * 80)
    logger.info("VISUALIZATION COMPLETED SUCCESSFULLY")
    logger.info(f"Plots saved to: {viz_dir}")
    logger.info("=" * 80)
    
    # List created files
    logger.info("\nCreated files:")
    for plot_file in viz_dir.glob("*.png"):
        logger.info(f"  - {plot_file.name}")


if __name__ == "__main__":
    main()
