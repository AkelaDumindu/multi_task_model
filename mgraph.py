import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.ticker import PercentFormatter
import os

# ==========================================
# ⚙️ CONFIGURATION
# ==========================================
DATA_FILE_PATH = "data/combined_dataset.csv"   # <--- UPDATE THIS
COL_ASSIGNEE = "assignee"                   # <--- Column name for developers

def plot_pareto_chart():
    if not os.path.exists(DATA_FILE_PATH):
        print(f"❌ Error: File not found at {DATA_FILE_PATH}")
        return

    # 1. Load and Prepare Data
    df = pd.read_csv(DATA_FILE_PATH)
    
    # Count issues per developer
    counts = df[COL_ASSIGNEE].value_counts()
    
    # We will plot top 20 developers to keep it readable, but calculate stats on all
    top_n = 20
    subset = counts.head(top_n)
    
    # Calculate Cumulative Percentage
    cumulative_percentage = counts.cumsum() / counts.sum() * 100
    subset_cum_perc = cumulative_percentage.head(top_n)

    # 2. Setup Plot (Dual Axis)
    fig, ax1 = plt.subplots(figsize=(12, 7))
    sns.set_theme(style="white")

    # Bar Plot (Counts) on Left Axis
    sns.barplot(x=subset.index, y=subset.values, color="#3498db", alpha=0.8, ax=ax1)
    ax1.set_ylabel("Number of Issues Solved", fontsize=12, weight='bold', color="#2980b9")
    ax1.set_xlabel("Developer Username", fontsize=12, weight='bold')
    ax1.tick_params(axis='y', labelcolor="#2980b9")
    ax1.set_xticklabels(subset.index, rotation=45, ha='right')

    # Line Plot (Cumulative %) on Right Axis
    ax2 = ax1.twinx()
    ax2.plot(subset.index, subset_cum_perc.values, color="#e74c3c", marker="D", ms=5, linewidth=2)
    ax2.set_ylabel("Cumulative Percentage (%)", fontsize=12, weight='bold', color="#c0392b")
    ax2.tick_params(axis='y', labelcolor="#c0392b")
    ax2.yaxis.set_major_formatter(PercentFormatter())
    
    # Add an 80% reference line (The 80/20 Rule)
    ax2.axhline(80, color="gray", linestyle="--", linewidth=1)
    ax2.text(len(subset)-1, 80.5, "80% Workload", color="gray", ha="right")

    # Title and Layout
    plt.title(f"Figure 3.2: Developer Workload Distribution (Pareto Chart)\nTop {top_n} Developers", fontsize=14, weight='bold')
    plt.tight_layout()

    # 3. Save
    output_filename = "Figure_3_2_Pareto_Distribution.png"
    plt.savefig(output_filename, dpi=300)
    print(f"✅ Graph saved as '{output_filename}'")
    plt.show()

if __name__ == "__main__":
    plot_pareto_chart()