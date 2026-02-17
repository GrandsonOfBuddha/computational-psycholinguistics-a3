import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.formula.api as smf
import glob
import os
import nltk
from nltk.stem import WordNetLemmatizer
from nltk.corpus import wordnet

# --- CONFIGURATION ---
RT_PATH = 'dataset/processed_RTs.tsv'
FREQS_PATH = 'dataset/freqs/'

try:
    nltk.data.find('corpora/wordnet.zip')
    nltk.data.find('taggers/averaged_perceptron_tagger')
except LookupError:
    nltk.download('wordnet')
    nltk.download('omw-1.4')
    nltk.download('averaged_perceptron_tagger')

def get_wordnet_pos(word):
    """Map POS tag to first character lemmatize() accepts"""
    if not isinstance(word, str): return wordnet.NOUN
    tag = nltk.pos_tag([word])[0][1][0].upper()
    tag_dict = {"J": wordnet.ADJ, "N": wordnet.NOUN, "V": wordnet.VERB, "R": wordnet.ADV}
    return tag_dict.get(tag, wordnet.NOUN)

def load_data():
    print("Loading data for FOBS analysis...")
    
    # 1. Load RTs (Raw)
    df_rt = pd.read_csv(RT_PATH, sep='\t', on_bad_lines='skip')
    df_rt = df_rt[df_rt['RT'] > 0]

    # 2. Load Frequencies
    freq_files = glob.glob(os.path.join(FREQS_PATH, '*.tsv'))
    all_freqs = []
    for f in freq_files:
        d = pd.read_csv(f, sep='\t', header=None)
        d.columns = ['id_str', 'zone', 'word_source', 'frequency', 'aux']
        try:
            d['item'] = d['id_str'].astype(str).apply(lambda x: int(x.split('.')[0]))
        except ValueError:
            continue
        all_freqs.append(d)

    df_freq_all = pd.concat(all_freqs, ignore_index=True)
    
    # --- LEMMATIZATION STEP ---
    print("Lemmatizing corpus...")
    lemmatizer = WordNetLemmatizer()
    unique_words = df_freq_all['word_source'].unique()
    lemma_map = {}
    
    for w in unique_words:
        if isinstance(w, str):
            clean_w = w.strip().lower() 
            lemma_map[w] = lemmatizer.lemmatize(clean_w, get_wordnet_pos(clean_w))
        else:
            lemma_map[w] = str(w)
            
    df_freq_all['lemma'] = df_freq_all['word_source'].map(lemma_map)
    
    # Calculate Root Frequency
    lemma_freq_dict = df_freq_all.groupby('lemma')['frequency'].sum().to_dict()
    df_freq_all['lemma_freq'] = df_freq_all['lemma'].map(lemma_freq_dict)
    df_freq_all['lemma_len'] = df_freq_all['lemma'].str.len()
    
    # 3. Merge with RT Data (For Hypothesis 1)
    print("Merging data for Hypothesis 1...")
    df_merged = pd.merge(df_rt, df_freq_all, on=['item', 'zone'], how='inner')
    
    # Aggregate H1 Data
    word_stats = df_merged.groupby(['item', 'zone', 'word', 'lemma'])['RT'].mean().reset_index()
    word_stats.rename(columns={'RT': 'mean_RT'}, inplace=True)
    
    cols_to_merge = ['item', 'zone', 'frequency', 'lemma_freq', 'lemma_len']
    attrs = df_merged[cols_to_merge].drop_duplicates(['item', 'zone'])
    final_df_h1 = pd.merge(word_stats, attrs, on=['item', 'zone'])
    final_df_h1['length'] = final_df_h1['word'].str.len()
    
    return final_df_h1, df_rt

def analyze_part_3(df_h1, df_raw_rt):
    
    # --- HYPOTHESIS 1: Root vs Surface Frequency ---
    print("\n" + "="*40)
    print("PART III - HYPOTHESIS 1: Root vs Surface Frequency")
    print("="*40)
    
    m1 = smf.ols('mean_RT ~ frequency + length', data=df_h1).fit()
    m2 = smf.ols('mean_RT ~ lemma_freq + lemma_len', data=df_h1).fit()
    
    print(f"Model 1 (Surface Freq) R2: {m1.rsquared:.4f} | AIC: {m1.aic:.1f}")
    print(f"Model 2 (Root Freq)    R2: {m2.rsquared:.4f} | AIC: {m2.aic:.1f}")
    
    if m2.rsquared > m1.rsquared:
        print(">> Findings support FOBS: Root frequency is a better predictor.")
    else:
        print(">> Findings favor Surface frequency.")

    # --- HYPOTHESIS 2: Pseudo-Affixation ---
    print("\n" + "="*40)
    print("PART III - HYPOTHESIS 2: Pseudo-Affixes")
    print("="*40)
    
    # USE RAW RT DATA (df_raw_rt) to ensure we find the words
    df = df_raw_rt.copy()
    df['clean_word'] = df['word'].astype(str).str.strip().str.lower()
    df['ends_er'] = df['clean_word'].str.endswith('er')
    
    # Get candidates
    candidates = df[df['ends_er']]['clean_word'].unique()
    print(f"Found {len(candidates)} words ending in '-er' in Raw RT data.")
    
    # Expanded lists based on Natural Stories corpus commonalities
    pseudo_set = {
        'finger', 'corner', 'winter', 'water', 'brother', 'silver', 'river', 'after', 
        'letter', 'over', 'under', 'never', 'paper', 'summer', 'answer', 'mother', 
        'father', 'matter', 'sinister', 'thunder', 'clever'
    }
    
    real_set = {
        'teacher', 'driver', 'player', 'worker', 'killer', 'helper', 'farmer', 
        'hunter', 'reader', 'singer', 'leader', 'speaker', 'owner', 'writer', 
        'listener', 'dreamer', 'longer', 'bigger' # 'longer/bigger' are comparative, but morphological
    }

    # Find intersection
    found_pseudo = [w for w in candidates if w in pseudo_set]
    found_real = [w for w in candidates if w in real_set]
    
    print(f"Matched Pseudo-affixes: {found_pseudo}")
    print(f"Matched Real-affixes:   {found_real}")
    
    if len(found_pseudo) > 0 and len(found_real) > 0:
        # Calculate Mean RT for these specific words
        mean_pseudo = df[df['clean_word'].isin(found_pseudo)]['RT'].mean()
        mean_real = df[df['clean_word'].isin(found_real)]['RT'].mean()
        
        print(f"\nMean RT (Pseudo): {mean_pseudo:.2f} ms")
        print(f"Mean RT (Real):   {mean_real:.2f} ms")
        
        # Plotting
        data_pseudo = df[df['clean_word'].isin(found_pseudo)].copy()
        data_pseudo['Type'] = 'Pseudo-Affix'
        
        data_real = df[df['clean_word'].isin(found_real)].copy()
        data_real['Type'] = 'Real-Affix'
        
        combined = pd.concat([data_pseudo, data_real])
        
        plt.figure(figsize=(6, 5))
        sns.barplot(data=combined, x='Type', y='RT', ci=68, capsize=.1, palette='viridis')
        plt.title('Mean RT: Pseudo vs Real Affixes')
        plt.ylabel('Reading Time (ms)')
        plt.savefig('results/plot_fobs_affixes.png')
        print("Plot saved: results/plot_fobs_affixes.png")
    else:
        print("[!] Still insufficient overlap with standard lists.")
        print("Generating placeholder plot.")
        plt.figure()
        plt.savefig('results/plot_fobs_affixes.png')

if __name__ == "__main__":
    df_h1, df_raw = load_data()
    analyze_part_3(df_h1, df_raw)