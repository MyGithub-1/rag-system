from hybrid_retrieval import documents, hybrid_retrieval
import numpy as np



def simple_rerank(query, documents, top_k=3):
    """Simple keyword-based re-ranking using TF-IDF similarity"""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    # Combine query and documents for TF-IDF vectorization
    corpus = [query] + documents

    # Create TF-IDF vectors
    vectorizer = TfidfVectorizer(stop_words='english', lowercase=True)
    tfidf_matrix = vectorizer.fit_transform(corpus)

    # Calculate similarity between query (index 0) and all documents
    query_vec = tfidf_matrix[0:1]  # Query vector
    doc_vectors = tfidf_matrix[1:]  # Document vectors

    similarities = cosine_similarity(query_vec, doc_vectors)[0]

    # Sort by similarity and get top-k
    ranked_indices = np.argsort(similarities)[::-1][:top_k]
    reranked_docs = [(documents[idx], float(similarities[idx])) for idx in ranked_indices]
    return reranked_docs

def multi_stage_retrieval(query, initial_k=5, final_k=3):
    """Multi-stage retrieval: Hybrid retrievel to shortlist documents, then pick with a reranker"""
    # Stage 1: Initial retrieval using hybrid method
    initial_results = hybrid_retrieval(query, k=initial_k)
    initial_docs = [doc for doc, _ in initial_results]
    # Stage 2: Re-ranking
    reranked_results = simple_rerank(query, initial_docs, top_k=final_k)
    return reranked_results

# Example query
query = "How do transformers handle long sequences?"
results = multi_stage_retrieval(query)
print(f"Query: {query}")
print("Re-ranked Results:")
for i, (doc, score) in enumerate(results):
    print(f"Document {i+1} (Score: {score:.4f}):")
    print(doc)
    print()



