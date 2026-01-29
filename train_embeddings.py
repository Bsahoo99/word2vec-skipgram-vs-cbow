"""
Word2Vec Training and Evaluation Script

Trains Skip-gram and CBOW models on the Brown corpus,
evaluates them using word similarity tasks, and compares
with pre-trained Google News embeddings.
"""

import nltk
from gensim.models import Word2Vec
from gensim import models
import gensim.downloader as api
import visualization

# Download and load the Brown corpus
nltk.download('brown', quiet=True)
from nltk.corpus import brown

def train_models():
    """Train Word2Vec models using Skip-gram and CBOW architectures."""
    print("Loading Brown corpus...")
    sentences = brown.sents()
    sentences_list = [list(sentence) for sentence in sentences]

    print("Training Skip-gram model...")
    model_skipgram = Word2Vec(sentences_list, sg=1)

    print("Training CBOW model...")
    model_cbow = Word2Vec(sentences_list, sg=0)

    # Save embeddings
    model_skipgram.wv.save_word2vec_format('skipgram_embeddings.txt')
    model_cbow.wv.save_word2vec_format('cbow_embeddings.txt')
    print("Embeddings saved to skipgram_embeddings.txt and cbow_embeddings.txt")

    return model_skipgram, model_cbow

def visualize_embeddings(model_skipgram, model_cbow):
    """Visualize word embeddings using t-SNE dimensionality reduction."""
    words_to_visualize = [
        "king", "queen", "man", "woman", "boy", "girl",
        "sun", "moon", "day", "night", "book", "music",
        "friend", "love", "peace", "war", "city", "town",
        "doctor", "nurse", "car", "house"
    ]

    print("\nVisualizing Skip-gram embeddings...")
    x_vals, y_vals, labels = visualization.reduce_dimensions(model_skipgram.wv)
    visualization.plot_with_matplotlib(x_vals, y_vals, labels, words_to_visualize)

    print("\nVisualizing CBOW embeddings...")
    x_vals, y_vals, labels = visualization.reduce_dimensions(model_cbow.wv)
    visualization.plot_with_matplotlib(x_vals, y_vals, labels, words_to_visualize)

def evaluate_embeddings():
    """Evaluate embeddings using Pearson correlation on word similarity task."""
    print("\nLoading embeddings for evaluation...")
    mv_sk = models.KeyedVectors.load_word2vec_format("skipgram_embeddings.txt", binary=False)
    mv_cb = models.KeyedVectors.load_word2vec_format("cbow_embeddings.txt", binary=False)

    print("Loading Google News embeddings (this may take a while)...")
    wv = api.load("word2vec-google-news-300")

    print("\nEvaluating word similarity correlations:")
    pearson_corr_sk = mv_sk.evaluate_word_pairs("word_pairs.txt")
    print(f"Skip-gram: {pearson_corr_sk}")

    pearson_corr_cb = mv_cb.evaluate_word_pairs("word_pairs.txt")
    print(f"CBOW: {pearson_corr_cb}")

    pearson_corr_wv = wv.evaluate_word_pairs("word_pairs.txt")
    print(f"Google News: {pearson_corr_wv}")

    return mv_sk, mv_cb, wv

def find_similar_words(mv_sk, mv_cb, wv):
    """Find most similar words using different embedding models."""
    query_words = ["king", "woman", "city", "love", "war"]

    print("\n" + "="*50)
    print("Most Similar Words")
    print("="*50)

    for word in query_words:
        print(f"\n'{word}':")
        print(f"  Google News: {[w for w, _ in wv.most_similar(word)[:5]]}")
        print(f"  CBOW:        {[w for w, _ in mv_cb.most_similar(word)[:5]]}")
        print(f"  Skip-gram:   {[w for w, _ in mv_sk.most_similar(word)[:5]]}")

if __name__ == "__main__":
    # Train models
    model_skipgram, model_cbow = train_models()

    # Visualize embeddings
    visualize_embeddings(model_skipgram, model_cbow)

    # Evaluate and compare
    mv_sk, mv_cb, wv = evaluate_embeddings()

    # Find similar words
    find_similar_words(mv_sk, mv_cb, wv)
