"""
Recalculate paper-to-trending-topic similarity
Creates ONE TF-IDF and ONE Jaccard similarity score per paper
by comparing to a combined representation of all trending topics
"""

import pandas as pd
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from typing import Dict, Set
import json
import re


def simple_preprocess(text: str) -> str:
    """Simple text preprocessing"""
    # Convert to lowercase
    text = text.lower()
    # Remove special characters but keep spaces
    text = re.sub(r'[^a-z0-9\s]', ' ', text)
    # Remove extra whitespace
    text = ' '.join(text.split())
    return text


def tokenize(text: str) -> Set[str]:
    """Tokenize text into set of tokens"""
    return set(simple_preprocess(text).split())


def jaccard_similarity(set1: Set[str], set2: Set[str]) -> float:
    """Compute Jaccard similarity between two sets"""
    if not set1 and not set2:
        return 0.0
    intersection = len(set1.intersection(set2))
    union = len(set1.union(set2))
    if union == 0:
        return 0.0
    return intersection / union


def main():
    print('=' * 80)
    print('RECALCULATING PAPER-TO-TRENDING-TOPIC SIMILARITY')
    print('ONE TF-IDF score + ONE Jaccard score per paper')
    print('=' * 80)
    
    # Define paths
    papers_dir = Path('/Users/swayam/Downloads/1992')
    topics_file = Path('outputs/trending_topics_global.json')
    
    # Load topics from JSON
    print('\n📖 Loading topics...')
    with open(topics_file, 'r') as f:
        topics_data = json.load(f)
    
    # Extract topic strings
    if isinstance(topics_data, dict) and 'topics' in topics_data:
        topics = topics_data['topics']
    elif isinstance(topics_data, list):
        topics = topics_data
    elif isinstance(topics_data, dict):
        topics = list(topics_data.values())
    else:
        topics = [str(topics_data)]
    
    print(f'   Loaded {len(topics)} topics')
    
    # Combine all topics into one "trending topics" representation
    combined_topics_text = ' '.join(topics)
    print(f'   Combined topics text length: {len(combined_topics_text)} characters')
    
    # Load and preprocess papers
    print('\n📄 Loading papers...')
    paper_files = list(papers_dir.glob('*.txt'))
    print(f'   Found {len(paper_files)} papers')
    
    paper_texts = {}
    print('   Preprocessing papers...')
    for i, paper_file in enumerate(paper_files, 1):
        if i % 100 == 0:
            print(f'      Processed {i}/{len(paper_files)} papers...')
        
        with open(paper_file, 'r', encoding='utf-8', errors='ignore') as f:
            text = f.read()
        
        preprocessed = simple_preprocess(text)
        paper_texts[paper_file.name] = preprocessed
    
    print(f'   ✓ Preprocessed {len(paper_texts)} papers')
    
    # ========================================================================
    # TF-IDF SIMILARITY (Paper vs Combined Trending Topics)
    # ========================================================================
    print('\n🔍 Computing TF-IDF similarities...')
    
    # Create corpus: all papers + combined topics
    paper_ids = list(paper_texts.keys())
    corpus = [paper_texts[pid] for pid in paper_ids] + [combined_topics_text]
    
    # Vectorize
    vectorizer = TfidfVectorizer(
        max_features=5000,
        min_df=2,
        max_df=0.8,
        lowercase=True,
        strip_accents='unicode'
    )
    tfidf_matrix = vectorizer.fit_transform(corpus)
    
    # Papers vs combined topics (last item in corpus)
    paper_vectors = tfidf_matrix[:-1]
    topic_vector = tfidf_matrix[-1]
    
    # Compute cosine similarity
    tfidf_similarities = cosine_similarity(paper_vectors, topic_vector).flatten()
    
    print(f'   ✓ Computed {len(tfidf_similarities)} TF-IDF scores')
    print(f'   TF-IDF range: [{tfidf_similarities.min():.4f}, {tfidf_similarities.max():.4f}]')
    print(f'   TF-IDF mean: {tfidf_similarities.mean():.4f}')
    
    # ========================================================================
    # JACCARD SIMILARITY (Paper vs Combined Trending Topics)
    # ========================================================================
    print('\n🔍 Computing Jaccard similarities...')
    
    # Tokenize combined topics
    topics_tokens = tokenize(combined_topics_text)
    print(f'   Combined topics: {len(topics_tokens)} unique tokens')
    
    # Compute Jaccard for each paper
    jaccard_similarities = []
    for paper_id in paper_ids:
        paper_tokens = tokenize(paper_texts[paper_id])
        sim = jaccard_similarity(paper_tokens, topics_tokens)
        jaccard_similarities.append(sim)
    
    print(f'   ✓ Computed {len(jaccard_similarities)} Jaccard scores')
    print(f'   Jaccard range: [{min(jaccard_similarities):.4f}, {max(jaccard_similarities):.4f}]')
    print(f'   Jaccard mean: {sum(jaccard_similarities)/len(jaccard_similarities):.4f}')
    
    # ========================================================================
    # CREATE OUTPUT FILES (2 SEPARATE FILES)
    # ========================================================================
    print('\n💾 Creating output files...')
    
    # TF-IDF results
    tfidf_results = pd.DataFrame({
        'paper_filename': paper_ids,
        'similarity_score': tfidf_similarities
    })
    
    # Jaccard results
    jaccard_results = pd.DataFrame({
        'paper_filename': paper_ids,
        'similarity_score': jaccard_similarities
    })
    
    # Save to separate CSV files
    output_dir = Path('outputs')
    output_dir.mkdir(parents=True, exist_ok=True)
    
    tfidf_path = output_dir / 'tfidf_similarity_overall.csv'
    jaccard_path = output_dir / 'jaccard_similarity_overall.csv'
    
    tfidf_results.to_csv(tfidf_path, index=False)
    jaccard_results.to_csv(jaccard_path, index=False)
    
    print(f'   ✓ Saved TF-IDF to: {tfidf_path}')
    print(f'   ✓ Saved Jaccard to: {jaccard_path}')
    
    print(f'\n📊 Sample TF-IDF results:')
    print(tfidf_results.head(5))
    
    print(f'\n📊 Sample Jaccard results:')
    print(jaccard_results.head(5))
    
    print(f'\n✅ SUCCESS!')
    print(f'   Each paper now has:')
    print(f'      - ONE TF-IDF similarity score (to combined trending topics)')
    print(f'      - ONE Jaccard similarity score (to combined trending topics)')
    print(f'   Saved as 2 separate files with same format as original')
    print(f'   Total: 2 similarity features per paper (vs 216 before)')


if __name__ == '__main__':
    main()
