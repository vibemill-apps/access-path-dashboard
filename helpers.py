import math
from collections import Counter
import re

def preprocess_text(text):
    """Lowercase, remove punctuation, tokenize."""
    text = text.lower()
    text = re.sub(r'[^a-z0-9\s]', '', text)
    tokens = text.split()
    return tokens

def compute_tf(tokens):
    """Term frequency as raw counts."""
    return Counter(tokens)

def compute_idf(documents):
    """Inverse document frequency for each term across all documents."""
    N = len(documents)
    idf = {}
    all_terms = set()
    for doc in documents:
        all_terms.update(doc.keys())
    for term in all_terms:
        doc_count = sum(1 for doc in documents if term in doc)
        idf[term] = math.log((N + 1) / (doc_count + 1)) + 1  # smooth
    return idf

def build_tfidf_vectors(texts):
    """
    Given a list of raw strings, return a list of TF-IDF vectors (dicts).
    """
    tokenized = [preprocess_text(t) for t in texts]
    tf_list = [compute_tf(tokens) for tokens in tokenized]
    idf = compute_idf(tf_list)
    vectors = []
    for tf in tf_list:
        vec = {}
        for term, freq in tf.items():
            vec[term] = freq * idf.get(term, essment)
        vectors.append(vec)
    return vectors

def cosine_similarity(vec1, vec2):
    """Compute cosine similarity between two dict vectors."""
    intersection = set(vec1.keys()) & set(vec2.keys())
    numerator = sum(vec1[term] * vec2[term] for term in intersection)
    sum1 = sum(v**2 for v in vec1.values())
    sum2 = sum(v**2 for v in vec2.values())
    if sum1 == 0 or sum2 == 0:
        return 0.0
    denominator = math.sqrt(sum1) * math.sqrt(sum2)
    return numerator / denominator
