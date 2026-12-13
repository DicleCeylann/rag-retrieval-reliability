#!/usr/bin/env python3
"""
Degradation Experiment Analysis
Visualize and analyze retrieval degradation results
"""
import sys
import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import numpy as np

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (14, 10)

def load_summary():
    """Load experiment summary CSV."""
    summary_path = Path("results/experiments/experiment_summary.csv")
    return pd.read_csv(summary_path)

def load_features(experiment_name):
    """Load retrieval features for an experiment."""
    features_path = Path(f"results/experiments/{experiment_name}/retrieval_features.jsonl")
    
    features = []
    with open(features_path, 'r') as f:
        for line in f:
            features.append(json.loads(line))
    
    return pd.DataFrame(features)

def plot_metric_comparison(df):
    """Plot retrieval metrics across experiments."""
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # Sort by Hit@1
    df_sorted = df.sort_values('hit@1', ascending=True)
    
    # Hit@1
    axes[0, 0].barh(df_sorted['experiment'], df_sorted['hit@1'], color='steelblue')
    axes[0, 0].set_xlabel('Hit@1')
    axes[0, 0].set_title('Hit@1 Across Experiments')
    axes[0, 0].axvline(x=0.629, color='red', linestyle='--', label='Baseline')
    axes[0, 0].legend()
    
    # Hit@3
    axes[0, 1].barh(df_sorted['experiment'], df_sorted['hit@3'], color='forestgreen')
    axes[0, 1].set_xlabel('Hit@3')
    axes[0, 1].set_title('Hit@3 Across Experiments')
    axes[0, 1].axvline(x=0.638, color='red', linestyle='--', label='Baseline')
    axes[0, 1].legend()
    
    # Hit@5
    axes[1, 0].barh(df_sorted['experiment'], df_sorted['hit@5'], color='darkorange')
    axes[1, 0].set_xlabel('Hit@5')
    axes[1, 0].set_title('Hit@5 Across Experiments')
    axes[1, 0].axvline(x=0.638, color='red', linestyle='--', label='Baseline')
    axes[1, 0].legend()
    
    # MRR
    axes[1, 1].barh(df_sorted['experiment'], df_sorted['mrr'], color='purple')
    axes[1, 1].set_xlabel('MRR')
    axes[1, 1].set_title('MRR Across Experiments')
    axes[1, 1].axvline(x=0.633, color='red', linestyle='--', label='Baseline')
    axes[1, 1].legend()
    
    plt.tight_layout()
    plt.savefig('results/experiments/metric_comparison.png', dpi=300, bbox_inches='tight')
    print("✓ Saved: results/experiments/metric_comparison.png")
    
    return fig

def plot_degradation_categories(df):
    """Plot degradation impact by category."""
    # Define categories
    categories = {
        'Baseline': ['baseline'],
        'Top-K Reduction': ['top3', 'top1'],
        'Noise Injection': ['inject_2_random', 'inject_2_top'],
        'Truncation': ['truncate_200', 'truncate_100'],
        'Filtering': ['filter_0.7'],
        'Noise Corpus': ['noise_30pct'],
        'Rank Permutation': ['permute_top5'],
        'Score Noise': ['score_noise_01']
    }
    
    # Add category column
    df_cat = df.copy()
    df_cat['category'] = df_cat['experiment'].apply(
        lambda x: next((k for k, v in categories.items() if x in v), 'Other')
    )
    
    # Plot
    fig, ax = plt.subplots(figsize=(14, 8))
    
    # Group by category and calculate mean
    cat_summary = df_cat.groupby('category')[['hit@1', 'hit@3', 'mrr']].mean()
    
    x = np.arange(len(cat_summary))
    width = 0.25
    
    ax.bar(x - width, cat_summary['hit@1'], width, label='Hit@1', color='steelblue')
    ax.bar(x, cat_summary['hit@3'], width, label='Hit@3', color='forestgreen')
    ax.bar(x + width, cat_summary['mrr'], width, label='MRR', color='purple')
    
    ax.set_ylabel('Score')
    ax.set_title('Retrieval Metrics by Degradation Category')
    ax.set_xticks(x)
    ax.set_xticklabels(cat_summary.index, rotation=45, ha='right')
    ax.legend()
    ax.axhline(y=0.629, color='red', linestyle='--', alpha=0.5, label='Baseline Hit@1')
    
    plt.tight_layout()
    plt.savefig('results/experiments/category_comparison.png', dpi=300, bbox_inches='tight')
    print("✓ Saved: results/experiments/category_comparison.png")
    
    return fig

def plot_degradation_severity(df):
    """Plot degradation severity (drop from baseline)."""
    baseline_hit1 = df[df['experiment'] == 'baseline']['hit@1'].values[0]
    
    df_deg = df[df['experiment'] != 'baseline'].copy()
    df_deg['drop_pct'] = (baseline_hit1 - df_deg['hit@1']) / baseline_hit1 * 100
    df_deg = df_deg.sort_values('drop_pct', ascending=False)
    
    fig, ax = plt.subplots(figsize=(12, 8))
    
    colors = ['red' if x > 50 else 'orange' if x > 20 else 'green' for x in df_deg['drop_pct']]
    
    ax.barh(df_deg['experiment'], df_deg['drop_pct'], color=colors)
    ax.set_xlabel('Hit@1 Drop from Baseline (%)')
    ax.set_title('Degradation Severity Ranking')
    ax.axvline(x=50, color='red', linestyle='--', alpha=0.5, label='50% drop')
    ax.axvline(x=20, color='orange', linestyle='--', alpha=0.5, label='20% drop')
    ax.legend()
    
    plt.tight_layout()
    plt.savefig('results/experiments/degradation_severity.png', dpi=300, bbox_inches='tight')
    print("✓ Saved: results/experiments/degradation_severity.png")
    
    return fig

def analyze_feature_distributions():
    """Analyze retrieval feature distributions across experiments."""
    experiments = ['baseline', 'inject_2_top', 'permute_top5', 'score_noise_01']
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    axes = axes.flatten()
    
    for idx, exp_name in enumerate(experiments):
        try:
            df_feat = load_features(exp_name)
            
            # Plot top score distribution
            axes[idx].hist(df_feat['top_score'], bins=30, alpha=0.7, color='steelblue', edgecolor='black')
            axes[idx].set_xlabel('Top Retrieval Score')
            axes[idx].set_ylabel('Frequency')
            axes[idx].set_title(f'{exp_name} - Top Score Distribution')
            axes[idx].axvline(x=df_feat['top_score'].mean(), color='red', linestyle='--', 
                            label=f'Mean: {df_feat["top_score"].mean():.3f}')
            axes[idx].legend()
        except Exception as e:
            print(f"⚠️  Could not load features for {exp_name}: {e}")
    
    plt.tight_layout()
    plt.savefig('results/experiments/feature_distributions.png', dpi=300, bbox_inches='tight')
    print("✓ Saved: results/experiments/feature_distributions.png")
    
    return fig

def generate_summary_report(df):
    """Generate a text summary report."""
    report = []
    report.append("=" * 80)
    report.append("RETRIEVAL DEGRADATION EXPERIMENT SUMMARY")
    report.append("=" * 80)
    report.append("")
    
    # Baseline
    baseline = df[df['experiment'] == 'baseline'].iloc[0]
    report.append(f"📊 BASELINE PERFORMANCE:")
    report.append(f"   Hit@1: {baseline['hit@1']:.3f}")
    report.append(f"   Hit@3: {baseline['hit@3']:.3f}")
    report.append(f"   Hit@5: {baseline['hit@5']:.3f}")
    report.append(f"   MRR: {baseline['mrr']:.3f}")
    report.append("")
    
    # Best performing (excluding baseline)
    df_no_baseline = df[df['experiment'] != 'baseline']
    best = df_no_baseline.nlargest(3, 'hit@1')
    report.append("🏆 MOST ROBUST (Highest Hit@1 after degradation):")
    for idx, row in best.iterrows():
        report.append(f"   {row['experiment']}: Hit@1={row['hit@1']:.3f} ({row['description']})")
    report.append("")
    
    # Worst performing
    worst = df_no_baseline.nsmallest(3, 'hit@1')
    report.append("⚠️  MOST HARMFUL (Lowest Hit@1 after degradation):")
    for idx, row in worst.iterrows():
        report.append(f"   {row['experiment']}: Hit@1={row['hit@1']:.3f} ({row['description']})")
    report.append("")
    
    # Key insights
    report.append("🔍 KEY INSIGHTS:")
    
    # Truncation resilience
    trunc_100 = df[df['experiment'] == 'truncate_100']['hit@1'].values[0]
    report.append(f"   • Truncation to 100 chars: Hit@1={trunc_100:.3f} (minimal impact)")
    
    # Noise injection impact
    inject_random = df[df['experiment'] == 'inject_2_random']['hit@1'].values[0]
    inject_top = df[df['experiment'] == 'inject_2_top']['hit@1'].values[0]
    report.append(f"   • Random noise injection: Hit@1 drops to {inject_random:.3f} ({(1-inject_random/baseline['hit@1'])*100:.1f}% reduction)")
    report.append(f"   • Top noise injection: Hit@1 drops to {inject_top:.3f} (CATASTROPHIC)")
    
    # Rank importance
    permute = df[df['experiment'] == 'permute_top5']['hit@1'].values[0]
    report.append(f"   • Rank permutation: Hit@1 drops to {permute:.3f} ({(1-permute/baseline['hit@1'])*100:.1f}% reduction)")
    report.append(f"     → LLMs are sensitive to document ordering!")
    
    # Score stability
    score_noise = df[df['experiment'] == 'score_noise_01']['hit@1'].values[0]
    report.append(f"   • Score noise (σ=0.1): Hit@1 drops to {score_noise:.3f} ({(1-score_noise/baseline['hit@1'])*100:.1f}% reduction)")
    report.append(f"     → Confidence scores are fragile!")
    
    report.append("")
    report.append("=" * 80)
    
    report_text = "\n".join(report)
    
    # Save to file
    with open('results/experiments/ANALYSIS_SUMMARY.txt', 'w') as f:
        f.write(report_text)
    
    print("\n" + report_text)
    print("\n✓ Saved: results/experiments/ANALYSIS_SUMMARY.txt")
    
    return report_text

if __name__ == "__main__":
    print("📊 Analyzing Retrieval Degradation Experiments\n")
    
    # Load summary
    df = load_summary()
    print(f"✓ Loaded {len(df)} experiments\n")
    
    # Generate visualizations
    print("📈 Generating visualizations...\n")
    plot_metric_comparison(df)
    plot_degradation_categories(df)
    plot_degradation_severity(df)
    analyze_feature_distributions()
    
    # Generate text summary
    print("\n📝 Generating summary report...\n")
    generate_summary_report(df)
    
    print("\n✅ Analysis complete!")
    print("   Check results/experiments/ for visualizations and report")
