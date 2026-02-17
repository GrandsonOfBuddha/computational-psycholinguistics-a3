import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import glob
import os
from scipy.stats import pearsonr

# --- Configuration ---

RT_PATH = 'dataset/processed_RTs.tsv'
FREQS_PATH = 'dataset/freqs/'

def load_and_prep_data():
    print("Loading Reading Time data...")
    # Load RT data
    df_rt = pd.read_csv(RT_PATH, sep='\t', on_bad_lines='skip')
    df_rt = df_rt[df_rt['RT'] > 0] # Filter valid RTs

    print("Loading Frequency data...")
    freq_files = glob.glob(os.path.join(FREQS_PATH, '*.tsv'))
    
    all_freqs = []
    
    for f in freq_files:
        # Load without header since the file has none
        d_freq = pd.read_csv(f, sep='\t', header=None)
        
        # Manually assign column names based on Natural Stories structure
        # Col 0: ID (e.g., 1.2.whole), Col 1: Zone, Col 2: Word, Col 3: Frequency
        # We only strictly need Zone, Word, and Frequency.
        # We name them generically to avoid errors.
        d_freq.columns = ['id_str', 'zone', 'word_text', 'frequency', 'freq_aux']
        
        # Extract 'item' (story ID) from the 'id_str' column (e.g., '1.2.whole' -> 1)
        # The structure is Item.Sentence.Region
        try:
            d_freq['item'] = d_freq['id_str'].astype(str).apply(lambda x: int(x.split('.')[0]))
        except ValueError:
            continue # Skip rows where ID format is unexpected

        all_freqs.append(d_freq)

    if not all_freqs:
        raise ValueError("No frequency files found! Check your FREQS_PATH.")

    # Combine all frequency shards
    df_freq_all = pd.concat(all_freqs, ignore_index=True)

    print("Merging datasets...")
    # Merge on 'item' and 'zone'. 
    # 'item' ensures we are in the right story, 'zone' ensures we are on the right word.
    df_merged = pd.merge(df_rt, df_freq_all, on=['item', 'zone'], how='inner')
    
    return df_merged

def analyze_part_1(df):
    """
    Performs the aggregation, plotting, and correlation for Part I.
    """
    # --- 1. Compute Mean RT per word ---
    # We group by item, zone, and word to get a unique identifier for every word instance
    # "mean RT per word" [cite: 13]
    word_stats = df.groupby(['item', 'zone', 'word'])['RT'].mean().reset_index()
    word_stats.rename(columns={'RT': 'mean_RT'}, inplace=True)

    # We need to re-attach length and frequency to this aggregated dataframe
    # We can just take the first value found for length/freq since they are constant for the word
    # Assuming 'word_len' and 'frequency' columns exist after merge. 
    # If not, we calculate length and grab frequency.
    
    # Let's ensure we have the frequency column from the merge. 
    freq_col = [c for c in df.columns if 'freq' in c.lower()][0] # Auto-detect freq column
    
    # Merge back the freq and calculate length
    # getting unique attributes for each word instance
    attrs = df[['item', 'zone', 'word', freq_col]].drop_duplicates(['item', 'zone'])
    word_stats = pd.merge(word_stats, attrs, on=['item', 'zone', 'word'])
    
    # Calculate word length [cite: 14]
    word_stats['length'] = word_stats['word'].str.len()
    
    # --- Plotting ---
    sns.set_theme(style="whitegrid")
    
    # Plot 1: Word Length vs Mean RT [cite: 14]
    plt.figure(figsize=(10, 6))
    sns.lineplot(data=word_stats, x='length', y='mean_RT', marker='o')
    plt.title('Word Length vs. Mean Reading Time')
    plt.xlabel('Word Length (characters)')
    plt.ylabel('Mean RT (ms)')
    plt.savefig('results/plot_length_vs_rt.png')
    plt.show()

    # Plot 2: Word Frequency vs Mean RT [cite: 15]
    # Frequency is often Zipfian, so a log scale or hexbin might look better, 
    # but standard scatter is asked.
    plt.figure(figsize=(10, 6))
    sns.scatterplot(data=word_stats, x=freq_col, y='mean_RT', alpha=0.3)
    plt.title('Word Frequency vs. Mean Reading Time')
    plt.xlabel('Word Frequency')
    plt.ylabel('Mean RT (ms)')
    plt.savefig('results/plot_freq_vs_rt.png')
    plt.show()

    # --- Correlations ---
    # Pearson's correlations [cite: 16, 17, 18]
    corr_len_freq, _ = pearsonr(word_stats['length'], word_stats[freq_col])
    corr_len_rt, _ = pearsonr(word_stats['length'], word_stats['mean_RT'])
    corr_freq_rt, _ = pearsonr(word_stats[freq_col], word_stats['mean_RT'])

    print("\n--- Part I: Correlation Results ---")
    print(f"Correlation (Length vs Frequency): {corr_len_freq:.4f}")
    print(f"Correlation (Length vs Mean RT):   {corr_len_rt:.4f}")
    print(f"Correlation (Frequency vs Mean RT): {corr_freq_rt:.4f}")

    return word_stats

# --- Execution ---
if __name__ == "__main__":
    full_data = load_and_prep_data()
    df_part1 = analyze_part_1(full_data)
    # --- Export Full Table to CSV ---
    output_filename = "results/full_word_metrics.csv"
    print(f"Exporting full table to {output_filename}...")
    
    # Select only the relevant columns
    export_df = df_part1[['word', 'length', 'frequency', 'mean_RT']]
    
    # Save to CSV (without the pandas index numbers)
    export_df.to_csv(output_filename, index=False)
    
    print("Export complete.")
    print("\nPart I Analysis Complete. Plots saved.")