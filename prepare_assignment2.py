"""Prepare the shared binary sentiment dataset from the Assignment 1 EDA export.
Run: python prepare_assignment2.py
Dependencies: pandas, scikit-learn
"""
from pathlib import Path
import hashlib
import re
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / 'Amazon_Reviews_cleaned.csv'
OUTPUT = ROOT / 'Amazon_Reviews_Assignment2.csv'
SEED = 42
# Zero-based row indices in the supplied Assignment 1 CSV, manually reviewed.
# These posts advertise purported support numbers or contain repeated helpline ads.
SPAM_ROWS = [6318, 7730, 8056, 9179, 9381, 12717, 12762, 12811,
             12869, 12872, 12918, 12930, 13320, 14024, 15272,
             16187, 16191, 16196, 16208, 16212]
SOURCE_SHA256 = 'a1e24a464ad5da5c5d02b477fc486b1acfdb5551aad899ac9e0affa0b6d162af'


def clean_text(text):
    # General cleaning only: preserve case, punctuation, negation and wording.
    text = re.sub(r'</?[A-Za-z][A-Za-z0-9]*(?:\s+[^<>]*?)?\s*/?>', ' ', text)
    text = re.sub(r'https?://[^\s<>]+|\bwww\.[^\s<>]+', ' ', text, flags=re.I)
    return re.sub(r'\s+', ' ', text).strip()


def main():
    # Row-based manual spam exclusions are specific to this exact source export.
    if hashlib.sha256(SOURCE.read_bytes()).hexdigest() != SOURCE_SHA256:
        raise ValueError('Source CSV differs from the reviewed file. Review spam row IDs before proceeding.')
    df = pd.read_csv(SOURCE)
    print('Assignment 1 cleaned rows:', len(df))
    expected = df['rating'].map({1:'Negative', 2:'Negative', 3:'Neutral', 4:'Positive', 5:'Positive'})
    assert expected.notna().all() and expected.eq(df['sentiment']).all()
    df['review_id'] = df.index
    # Exclude neutral reviews for the planned binary task.
    df = df[df['sentiment'].isin(['Negative', 'Positive'])].copy()
    print('Neutral removed:', len(expected) - len(df))
    before = len(df)
    df = df[~df['review_id'].isin(SPAM_ROWS)].copy()
    print('Manually flagged suspected spam removed:', before - len(df))
    df['review_text'] = df['Review Text'].fillna('').map(clean_text)
    before = len(df)
    df = df[df['review_text'].ne('')].copy()
    print('Empty after general cleaning removed:', before - len(df))
    # Match case/whitespace-normalized text to prevent identical review leakage.
    df['_key'] = df['review_text'].str.casefold()
    conflicts = df.groupby('_key')['sentiment'].nunique()
    conflicts = conflicts[conflicts > 1].index
    before = len(df)
    df = df[~df['_key'].isin(conflicts)].copy()
    print('Conflicting-label duplicate rows removed:', before - len(df))
    before = len(df)
    df = df.drop_duplicates('_key', keep='first').reset_index(drop=True)
    print('Remaining duplicate text copies removed:', before - len(df))
    df['label'] = df['sentiment'].map({'Negative':0, 'Positive':1})
    train_idx, test_idx = train_test_split(df.index, test_size=0.2,
                                          random_state=SEED, stratify=df['label'])
    df['split'] = 'train'
    df.loc[test_idx, 'split'] = 'test'
    df['cv_fold'] = -1  # test rows never participate in CV
    train = df.loc[train_idx].sort_index()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    for fold, (_, val_pos) in enumerate(cv.split(train, train['label'])):
        df.loc[train.index[val_pos], 'cv_fold'] = fold
    assert df['_key'].is_unique and df['review_id'].is_unique
    assert df.loc[df.split.eq('train'), 'cv_fold'].between(0,4).all()
    assert df.loc[df.split.eq('test'), 'cv_fold'].eq(-1).all()
    # Only review_text is an input feature. Other columns are labels or metadata.
    cols = ['review_id', 'review_text', 'label', 'sentiment', 'rating', 'year', 'split', 'cv_fold']
    df[cols].to_csv(OUTPUT, index=False, encoding='utf-8')
    print('\nFinal dataset:', len(df))
    print(pd.crosstab(df['split'], df['sentiment'], margins=True))
    print('\nCV folds:')
    print(pd.crosstab(df.loc[df.split.eq('train'), 'cv_fold'], df.loc[df.split.eq('train'), 'sentiment']))
    print('Saved:', OUTPUT.name)

if __name__ == '__main__':
    main()
