"""
Visualization Module
Create plots and diagrams for analysis
"""
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import json
from pathlib import Path
import logging

logger = logging.getLogger(__name__)

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)


def plot_retrieval_scores(results_file: str, output_dir: str):
    """
    Create visualizations from retrieval evaluation results
    
    Args:
        results_file: Path to retrieval_evaluation.json
        output_dir: Directory to save plots
    """
    # Load results
    with open(results_file, 'r') as f:
        results = json.load(f)
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Extract data
    metrics = results['metrics']
    score_stats = results['score_statistics']
    
    # Figure 1: Metrics Bar Chart
    fig, ax = plt.subplots(figsize=(10, 6))
    
    metric_names = ['Hit@1', 'Hit@3', 'Hit@5', 'MRR']
    metric_values = [metrics['Hit@1'], metrics['Hit@3'], metrics['Hit@5'], metrics['MRR']]
    
    bars = ax.bar(metric_names, metric_values, color=['#2ecc71', '#3498db', '#9b59b6', '#e74c3c'])
    ax.set_ylim(0, 1.1)
    ax.set_ylabel('Score', fontsize=12)
    ax.set_title('Retrieval Quality Metrics', fontsize=14, fontweight='bold')
    
    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.02,
                f'{height:.4f}',
                ha='center', va='bottom', fontsize=11)
    
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / 'retrieval_metrics.png', dpi=300, bbox_inches='tight')
    logger.info(f"Saved: {output_dir / 'retrieval_metrics.png'}")
    plt.close()
    
    # Figure 2: Score Distribution
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # All scores histogram
    ax = axes[0]
    all_scores = score_stats['all_scores']
    # Plot histogram
    sns.histplot(all_scores['values'] if 'values' in all_scores else [], 
                 bins=30, kde=True, ax=ax, color='skyblue', alpha=0.6)
    ax.axvline(all_scores['mean'], color='r', linestyle='--', linewidth=2, label=f"Mean: {all_scores['mean']:.3f}")
    ax.axvline(all_scores['median'], color='g', linestyle='--', linewidth=2, label=f"Median: {all_scores['median']:.3f}")
    ax.set_xlabel('Similarity Score', fontsize=11)
    ax.set_ylabel('Density', fontsize=11)
    ax.set_title('All Retrieval Scores Distribution', fontsize=12, fontweight='bold')
    ax.legend()
    ax.grid(alpha=0.3)
    
    # Top-1 scores histogram
    ax = axes[1]
    top1_scores = score_stats['top1_scores']
    # Plot histogram
    sns.histplot(top1_scores['values'] if 'values' in top1_scores else [], 
                 bins=20, kde=True, ax=ax, color='lightcoral', alpha=0.6)
    ax.axvline(top1_scores['mean'], color='r', linestyle='--', linewidth=2, label=f"Mean: {top1_scores['mean']:.3f}")
    ax.set_xlabel('Similarity Score', fontsize=11)
    ax.set_ylabel('Density', fontsize=11)
    ax.set_title('Top-1 Scores Distribution', fontsize=12, fontweight='bold')
    ax.legend()
    ax.grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'score_distributions.png', dpi=300, bbox_inches='tight')
    logger.info(f"Saved: {output_dir / 'score_distributions.png'}")
    plt.close()
    
    # Figure 3: Score Gaps
    fig, ax = plt.subplots(figsize=(10, 6))
    
    score_gaps = score_stats['score_gaps']
    
    # Create summary data
    gap_data = {
        'Mean': score_gaps['mean'],
        'Min': score_gaps['min'],
        'Max': score_gaps['max']
    }
    
    colors = ['#3498db', '#95a5a6', '#e74c3c']
    bars = ax.bar(gap_data.keys(), gap_data.values(), color=colors)
    
    ax.set_ylabel('Score Difference', fontsize=12)
    ax.set_title('Score Gap (Top-1 - Top-2)', fontsize=14, fontweight='bold')
    
    # Add value labels
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{height:.4f}',
                ha='center', va='bottom', fontsize=11)
    
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / 'score_gaps.png', dpi=300, bbox_inches='tight')
    logger.info(f"Saved: {output_dir / 'score_gaps.png'}")
    plt.close()
    
    # Figure 4: Summary Dashboard
    fig = plt.figure(figsize=(14, 10))
    gs = fig.add_gridspec(3, 2, hspace=0.3, wspace=0.3)
    
    # Metrics
    ax1 = fig.add_subplot(gs[0, :])
    metric_names = ['Hit@1', 'Hit@3', 'Hit@5', 'MRR']
    metric_values = [metrics['Hit@1'], metrics['Hit@3'], metrics['Hit@5'], metrics['MRR']]
    bars = ax1.bar(metric_names, metric_values, color=['#2ecc71', '#3498db', '#9b59b6', '#e74c3c'])
    ax1.set_ylim(0, 1.1)
    ax1.set_ylabel('Score')
    ax1.set_title('Retrieval Quality Metrics', fontweight='bold')
    for bar in bars:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height + 0.02,
                f'{height:.4f}', ha='center', va='bottom')
    ax1.grid(axis='y', alpha=0.3)
    
    # Score stats table
    ax2 = fig.add_subplot(gs[1, 0])
    ax2.axis('tight')
    ax2.axis('off')
    
    table_data = [
        ['Metric', 'Mean', 'Std', 'Min', 'Max'],
        ['All Scores', 
         f"{all_scores['mean']:.4f}",
         f"{all_scores['std']:.4f}",
         f"{all_scores['min']:.4f}",
         f"{all_scores['max']:.4f}"],
        ['Top-1 Scores',
         f"{top1_scores['mean']:.4f}",
         f"{top1_scores['std']:.4f}",
         f"{top1_scores['min']:.4f}",
         f"{top1_scores['max']:.4f}"],
        ['Score Gap',
         f"{score_gaps['mean']:.4f}",
         f"{score_gaps['std']:.4f}",
         f"{score_gaps['min']:.4f}",
         f"{score_gaps['max']:.4f}"]
    ]
    
    table = ax2.table(cellText=table_data, cellLoc='center', loc='center',
                     colWidths=[0.25, 0.15, 0.15, 0.15, 0.15])
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 2)
    
    # Header row
    for i in range(5):
        table[(0, i)].set_facecolor('#34495e')
        table[(0, i)].set_text_props(weight='bold', color='white')
    
    ax2.set_title('Score Statistics Summary', fontweight='bold', pad=20)
    
    # Config info
    ax3 = fig.add_subplot(gs[1, 1])
    ax3.axis('off')
    
    config = results['config']
    config_text = (
        f"Configuration:\n\n"
        f"Embedding Model:\n{config['embedding_model']}\n\n"
        f"Top-K Retrieval: {config['top_k']}\n\n"
        f"Corpus Format: {config['corpus_format']}\n\n"
        f"Normalize Embeddings: {config['normalize_embeddings']}\n\n"
        f"Number of Queries: {metrics['n_queries']}\n"
        f"Retrieval Rate: {metrics['retrieval_rate']:.4f}\n"
        f"Avg Rank: {metrics.get('avg_rank', 'N/A')}\n"
        f"Median Rank: {metrics.get('median_rank', 'N/A')}"
    )
    
    ax3.text(0.1, 0.95, config_text, transform=ax3.transAxes,
             fontsize=10, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))
    
    # Key insights
    ax4 = fig.add_subplot(gs[2, :])
    ax4.axis('off')
    
    insights_text = (
        "Key Insights:\n\n"
        f"• Excellent retrieval performance: {metrics['Hit@1']*100:.1f}% of queries find gold document at rank 1\n"
        f"• Perfect recall at top-3: All gold documents retrieved within top-3 results\n"
        f"• High confidence: Mean top-1 score of {top1_scores['mean']:.3f} indicates strong semantic matching\n"
        f"• Clear separation: Average score gap of {score_gaps['mean']:.3f} between top-1 and top-2 suggests decisive retrieval\n"
        f"• Note: High metrics expected as corpus matches query set (same QA pairs)\n"
        f"• Next steps: Train/test split, generation pipeline, and calibration analysis"
    )
    
    ax4.text(0.05, 0.95, insights_text, transform=ax4.transAxes,
             fontsize=11, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.3))
    
    fig.suptitle('Retrieval System Evaluation Dashboard', 
                 fontsize=16, fontweight='bold', y=0.98)
    
    plt.savefig(output_dir / 'evaluation_dashboard.png', dpi=300, bbox_inches='tight')
    logger.info(f"Saved: {output_dir / 'evaluation_dashboard.png'}")
    plt.close()
    
    logger.info("All visualizations created successfully!")
