import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.formula.api as smf
import glob
import os
import nltk

# --- CONFIGURATION ---
RT_PATH = 'dataset/processed_RTs.tsv'
FREQS_PATH = 'dataset/freqs/'
GPT3_PATH = 'dataset/all_stories_gpt3.csv' 

# Download NLTK data
try:
    nltk.data.find('taggers/averaged_perceptron_tagger')
    nltk.data.find('taggers/universal_tagset')
except LookupError:
    nltk.download('averaged_perceptron_tagger')
    nltk.download('universal_tagset')

def load_base_data():
    print("Loading Reading Time and Frequency data...")
    df_rt = pd.read_csv(RT_PATH, sep='\t', on_bad_lines='skip')
    df_rt = df_rt[df_rt['RT'] > 0]

    freq_files = glob.glob(os.path.join(FREQS_PATH, '*.tsv'))
    all_freqs = []
    for f in freq_files:
        d_freq = pd.read_csv(f, sep='\t', header=None)
        d_freq.columns = ['id_str', 'zone', 'word_text', 'frequency', 'freq_aux']
        try:
            d_freq['item'] = d_freq['id_str'].astype(str).apply(lambda x: int(x.split('.')[0]))
        except ValueError:
            continue
        all_freqs.append(d_freq)

    df_freq_all = pd.concat(all_freqs, ignore_index=True)
    df_merged = pd.merge(df_rt, df_freq_all, on=['item', 'zone'], how='inner')
    
    word_stats = df_merged.groupby(['item', 'zone', 'word'])['RT'].mean().reset_index()
    word_stats.rename(columns={'RT': 'mean_RT'}, inplace=True)
    
    attrs = df_merged[['item', 'zone', 'frequency']].drop_duplicates(['item', 'zone'])
    word_stats = pd.merge(word_stats, attrs, on=['item', 'zone'])
    word_stats['length'] = word_stats['word'].str.len()
    
    return word_stats

def load_gpt3_data():
    print("Loading GPT-3 data...")
    if not os.path.exists(GPT3_PATH):
        raise FileNotFoundError(f"Could not find {GPT3_PATH}")
        
    df_gpt = pd.read_csv(GPT3_PATH)
    df_gpt['item'] = df_gpt['story'] + 1
    df_gpt['zone'] = df_gpt.groupby('item').cumcount() + 1
    df_gpt['neg_log_prob'] = -df_gpt['logprob']
    
    return df_gpt[['item', 'zone', 'neg_log_prob']]

def get_word_category(word):
    if not isinstance(word, str): return 'other'
    try:
        tag = nltk.pos_tag([word], tagset='universal')[0][1]
    except:
        return 'other'
    if tag in ['NOUN', 'VERB', 'ADJ', 'ADV']:
        return 'content'
    else:
        return 'function'

def run_hypothesis_tests():
    # 1. Prepare Data
    df_base = load_base_data()
    df_gpt = load_gpt3_data()
    
    print("Merging datasets for Hypothesis Testing...")
    df = pd.merge(df_base, df_gpt, on=['item', 'zone'], how='inner')
    print(f"Data ready. Total word instances: {len(df)}")
    
    print("Tagging Part-of-Speech...")
    df['word_type'] = df['word'].apply(get_word_category)
    
    # --- HYPOTHESIS 1 ---
    print("\n" + "="*40)
    print("HYPOTHESIS 1: Frequency vs. GPT-3 Probability")
    print("="*40)
    
    m1 = smf.ols('mean_RT ~ frequency + length', data=df).fit()
    m2 = smf.ols('mean_RT ~ neg_log_prob + length', data=df).fit()
    
    print(f"Model 1 (Frequency) -> R-squared: {m1.rsquared:.4f} | AIC: {m1.aic:.1f}")
    print(f"Model 2 (GPT-3 Prob) -> R-squared: {m2.rsquared:.4f} | AIC: {m2.aic:.1f}")
    
    # Plot for Hypothesis 1
    print("Generating Hypothesis 1 Plot...")
    plt.figure(figsize=(8, 6))
    sns.regplot(data=df, x='neg_log_prob', y='mean_RT', 
                scatter_kws={'alpha': 0.5}, line_kws={'color': 'red'})
    plt.title('Effect of GPT-3 Surprisal on Reading Time')
    plt.xlabel('GPT-3 Surprisal (-log probability)')
    plt.ylabel('Mean Reading Time (ms)')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.savefig('results/plot_surprisal_vs_rt.png')
    plt.close()
    print("Saved: results/plot_surprisal_vs_rt.png")

    # --- HYPOTHESIS 2 ---
    print("\n" + "="*40)
    print("HYPOTHESIS 2: Content vs. Function Words")
    print("="*40)
    
    categories = ['content', 'function']
    
    for cat in categories:
        subset = df[df['word_type'] == cat]
        print(f"\n--- Category: {cat.upper()} ({len(subset)} words) ---")
        ms1 = smf.ols('mean_RT ~ frequency + length', data=subset).fit()
        ms2 = smf.ols('mean_RT ~ neg_log_prob + length', data=subset).fit()
        print(f"  Model (Freq) R2: {ms1.rsquared:.4f}")
        print(f"  Model (GPT3) R2: {ms2.rsquared:.4f}")

    # Plot for Hypothesis 2
    plt.figure(figsize=(8, 6))
    sns.boxplot(x='word_type', y='mean_RT', data=df, showfliers=False, palette="Set2")
    plt.title('Reading Time Distribution: Content vs Function')
    plt.ylabel('Mean RT (ms)')
    plt.xlabel('Word Category')
    plt.savefig('results/plot_content_function_rt.png')
    plt.close()
    print("Saved: results/plot_content_function_rt.png")

if __name__ == "__main__":
    run_hypothesis_tests()