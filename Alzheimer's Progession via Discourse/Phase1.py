
import pandas as pd
import numpy as np
import re
import warnings
warnings.filterwarnings('ignore')

from sklearn.preprocessing import LabelEncoder

# =============================================================================
# STEP 1 — RAW DATA LOADING & INSPECTION
# =============================================================================

print("=" * 65)
print("STEP 1 — Loading raw CSV")
print("=" * 65)

CSV_PATH = 'alzheimers_dataset.csv'   # update path if needed
df_raw = pd.read_csv(CSV_PATH)
df_raw.columns = df_raw.columns.str.strip()   # remove any accidental spaces

print(f"  Rows            : {len(df_raw)}")
print(f"  Columns         : {list(df_raw.columns)}")
print(f"  Missing values  :\n{df_raw.isnull().sum()}")
print(f"\n  Class counts:\n{df_raw['output'].value_counts()}")
print(f"\n  Sample transcript (first 120 chars):")
print(f"  '{df_raw['input'].iloc[0][:120]}...'")


# =============================================================================
# STEP 2 — COLUMN EXTRACTION & RENAMING
# =============================================================================

print("\n" + "=" * 65)
print("STEP 2 — Column extraction & renaming")
print("=" * 65)

df = pd.DataFrame()
df['text']  = df_raw['input'].str.strip()    # raw speech transcript
df['label'] = df_raw['output'].str.strip()   # class label

print(f"  Kept columns    : {list(df.columns)}")
print(f"  Shape           : {df.shape}")


# =============================================================================
# STEP 3 — TEXT CLEANING
# =============================================================================

print("\n" + "=" * 65)
print("STEP 3 — Text cleaning")
print("=" * 65)

def clean_text(text):
    """
    Returns a cleaned, lowercased version of a speech transcript.
    Preserves apostrophes (contractions) and sentence-ending punctuation
    needed for segmentation in the next step.
    """
    text = str(text).lower()                      # lowercase
    text = re.sub(r"outof", "out of", text)       # fix common run-on
    text = re.sub(r"[^a-z\s\.\!\?\']", " ", text) # keep letters, punct, '
    text = re.sub(r"'", " ", text)                # remove apostrophes now
    text = re.sub(r"\s+", " ", text).strip()      # collapse whitespace
    return text

df['text_clean'] = df['text'].apply(clean_text)

# Quick before / after sample
print(f"  Before: '{df['text'].iloc[4][:100]}'")
print(f"  After : '{df['text_clean'].iloc[4][:100]}'")


# =============================================================================
# STEP 4 — FILLER TOKEN REMOVAL
# =============================================================================

print("\n" + "=" * 65)
print("STEP 4 — Filler token removal")
print("=" * 65)

FILLERS = {
    'um', 'uh', 'oh', 'ah', 'hmm', 'hm', 'er',
    'okay', 'alright', 'well', 'imean', 'right',
    'so', 'like', 'you', 'know',
}

def remove_fillers(text):
    """
    Removes filler tokens from a cleaned transcript.
    Matches whole words only (word boundaries) to avoid partial replacements.
    """
    tokens = text.split()
    return " ".join(t for t in tokens if t not in FILLERS and len(t) > 1)

df['text_nf'] = df['text_clean'].apply(remove_fillers)   # nf = no fillers

# Show filler token count difference
avg_before = df['text_clean'].apply(lambda x: len(x.split())).mean()
avg_after  = df['text_nf'].apply(lambda x: len(x.split())).mean()
print(f"  Avg tokens before filler removal : {avg_before:.1f}")
print(f"  Avg tokens after  filler removal : {avg_after:.1f}")
print(f"  Avg fillers removed per sample   : {avg_before - avg_after:.1f}")


# =============================================================================
# STEP 5 — SENTENCE SEGMENTATION & TOKENIZATION
# =============================================================================

print("\n" + "=" * 65)
print("STEP 5 — Sentence segmentation & tokenization")
print("=" * 65)

def segment_sentences(text):
    """Returns a list of non-empty sentences from a transcript."""
    sentences = [s.strip() for s in re.split(r'[.!?]', text) if len(s.strip()) > 3]
    return sentences if sentences else [text]   # fallback: treat whole text as one

def tokenize(text):
    """Returns word token list from a cleaned string."""
    return text.split()

# Sample segmentation output
sample_sentences = segment_sentences(df['text_clean'].iloc[0])
print(f"  Sample transcript segmented into {len(sample_sentences)} sentences.")
print(f"  First 2 sentences:")
for s in sample_sentences[:2]:
    print(f"    - '{s}'")


# =============================================================================
# STEP 6 — DISCOURSE-LEVEL LINGUISTIC FEATURE EXTRACTION
# =============================================================================

print("\n" + "=" * 65)
print("STEP 6 — Linguistic feature extraction")
print("=" * 65)

HESITATION_MARKERS = [
    'wait', 'hmm', 'let me', 'i mean', 'i dont', 'i don',
    'oh', 'ah', 'um', 'uh', 'er', 'really',
]

def extract_features(raw_text, clean_text, nf_text):
    """
    Extracts 13 discourse-level linguistic features from a speech transcript.

    Parameters
    ----------
    raw_text   : original text (before any cleaning)
    clean_text : lowercased, punctuation-normalised text (with fillers)
    nf_text    : filler-removed text

    Returns
    -------
    dict of {feature_name: float}
    """
    # ── Tokenisation ──────────────────────────────────────────────────────────
    tokens_clean = tokenize(clean_text)          # with fillers, for rate calc
    tokens_nf    = tokenize(nf_text)             # without fillers
    sentences    = segment_sentences(clean_text)

    n_tokens    = len(tokens_clean)
    n_unique    = len(set(tokens_nf))
    n_sentences = max(len(sentences), 1)

    # ── Feature 1: Type-Token Ratio (lexical diversity) ───────────────────────
    # TTR = unique words / total content words
    # Lower TTR → smaller active vocabulary → associated with AD
    ttr = n_unique / max(len(tokens_nf), 1)

    # ── Feature 2: Average sentence length ───────────────────────────────────
    avg_sent_len = n_tokens / n_sentences

    # ── Feature 3: Filler rate ────────────────────────────────────────────────
    # Proportion of tokens that are disfluencies (um, uh, oh …)
    filler_count = sum(1 for t in tokens_clean if t in FILLERS)
    filler_rate  = filler_count / max(n_tokens, 1)

    # ── Feature 4: Word repetition rate ──────────────────────────────────────
    # Consecutive repeated words indicate word-finding difficulty (anomia)
    rep = sum(1 for i in range(1, len(tokens_clean))
              if tokens_clean[i] == tokens_clean[i-1])
    rep_rate = rep / max(n_tokens, 1)

    # ── Feature 5: First-person pronoun rate ─────────────────────────────────
    # Higher 1st-person use is associated with egocentric/impaired narration
    first_person = sum(1 for t in tokens_clean
                       if t in {'i', 'me', 'my', 'myself', 'mine'})
    pronoun_rate = first_person / max(n_tokens, 1)

    # ── Feature 6: Verb diversity ─────────────────────────────────────────────
    # Proxy: tokens ending in common verb suffixes
    verb_proxies = [t for t in tokens_nf
                    if t.endswith(('ing', 'ed', 'es', 'tion'))]
    verb_div = len(set(verb_proxies)) / max(len(verb_proxies), 1)

    # ── Feature 7 & 8: Discourse coherence + semantic drift variance ──────────
    # Coherence = mean Jaccard overlap between consecutive sentence word-sets
    # sem_drift_var = variance of those scores (high var → wandering topic)
    coherence_scores = []
    for i in range(1, len(sentences)):
        s1 = set(sentences[i-1].split())
        s2 = set(sentences[i].split())
        if s1 and s2:
            overlap = len(s1 & s2) / (len(s1 | s2) + 1e-9)
            coherence_scores.append(overlap)

    coherence    = np.mean(coherence_scores) if coherence_scores else 0.0
    sem_drift_var = np.var(coherence_scores) if len(coherence_scores) > 1 else 0.0

    # ── Feature 9: Hesitation marker rate ────────────────────────────────────
    hes_count = sum(clean_text.count(m) for m in HESITATION_MARKERS)
    hes_rate  = hes_count / max(n_tokens, 1)

    # ── Feature 10: Short sentence rate ──────────────────────────────────────
    # Incomplete utterances < 4 tokens signal fragmented speech
    short_sent = sum(1 for s in sentences if len(s.split()) < 4)
    short_sent_rate = short_sent / n_sentences

    return {
        'n_tokens':        n_tokens,           # total word count
        'n_unique_words':  n_unique,           # vocabulary size
        'ttr':             ttr,                # lexical diversity
        'avg_sent_len':    avg_sent_len,       # syntactic complexity proxy
        'filler_rate':     filler_rate,        # disfluency rate
        'rep_rate':        rep_rate,           # word repetition (anomia)
        'pronoun_rate':    pronoun_rate,       # 1st-person usage
        'verb_diversity':  verb_div,           # action vocabulary breadth
        'coherence':       coherence,          # discourse linkage
        'sem_drift_var':   sem_drift_var,      # topic wandering
        'hes_rate':        hes_rate,           # hesitation frequency
        'short_sent_rate': short_sent_rate,    # incomplete utterances
        'n_sentences':     n_sentences,        # utterance count
    }

# Apply to all rows
feat_records = []
for _, row in df.iterrows():
    feat_records.append(
        extract_features(row['text'], row['text_clean'], row['text_nf'])
    )

feat_df = pd.DataFrame(feat_records)

print(f"  Features extracted : {len(feat_df.columns)}")
print(f"  Feature names      : {list(feat_df.columns)}")
print(f"\n  Feature summary (mean per class):")

feat_df['label'] = df['label'].values
for feat in ['ttr', 'filler_rate', 'rep_rate', 'coherence', 'sem_drift_var']:
    dem = feat_df[feat_df['label'] == 'dementia'][feat].mean()
    ctl = feat_df[feat_df['label'] == 'control'][feat].mean()
    print(f"    {feat:<18s}  dementia={dem:.4f}   control={ctl:.4f}")

feat_df = feat_df.drop(columns=['label'])   # remove temp column


# =============================================================================
# STEP 7 — LABEL ENCODING
# =============================================================================

print("\n" + "=" * 65)
print("STEP 7 — Label encoding")
print("=" * 65)

le = LabelEncoder()
df['label_enc'] = le.fit_transform(df['label'])

print(f"  Encoding map : { {cls: int(le.transform([cls])[0]) for cls in le.classes_} }")
print(f"  Encoded label distribution:")
print(f"  {df['label_enc'].value_counts().to_dict()}")


# =============================================================================
# STEP 8 — SUMMARY
# =============================================================================

print("\n" + "=" * 65)
print("STEP 8 — Phase 1 verification summary")
print("=" * 65)

# Combine text + features + labels into one clean dataframe
phase1_df = pd.concat([
    df[['text', 'text_clean', 'text_nf', 'label', 'label_enc']].reset_index(drop=True),
    feat_df.reset_index(drop=True)
], axis=1)

print(f"  Final dataframe shape : {phase1_df.shape}")
print(f"  Columns               : {list(phase1_df.columns)}")
print(f"  Total samples         : {len(phase1_df)}")
print(f"  Dementia samples      : {sum(phase1_df['label'] == 'dementia')}")
print(f"  Control  samples      : {sum(phase1_df['label'] == 'control')}")
print(f"\n  Sample row (index 0):")
print(f"    text_clean   : '{phase1_df['text_clean'].iloc[0][:80]}...'")
print(f"    label        : {phase1_df['label'].iloc[0]}")
print(f"    label_enc    : {phase1_df['label_enc'].iloc[0]}")
print(f"    ttr          : {phase1_df['ttr'].iloc[0]:.4f}")
print(f"    filler_rate  : {phase1_df['filler_rate'].iloc[0]:.4f}")
print(f"    coherence    : {phase1_df['coherence'].iloc[0]:.4f}")

# Save phase 1 output for use in Phase 2 (feature engineering + modelling)
phase1_df.to_csv('phase1_output.csv', index=False)
print(f"\n  Saved: phase1_output.csv")
print(f"\n  Phase 1 (40%) complete. Ready for Phase 2: TF-IDF,")
print(f"  model training, evaluation & visualisation.")
print("=" * 65)