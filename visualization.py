"""
Visualization utilities for word embeddings.

Provides functions for dimensionality reduction using t-SNE
and plotting word embeddings in 2D space.
"""

from sklearn.manifold import TSNE
import numpy as np
import matplotlib.pyplot as plt


def reduce_dimensions(wv):
    """
    Reduce word vectors to 2 dimensions using t-SNE.

    Args:
        wv: Word vectors from gensim model

    Returns:
        tuple: (x_vals, y_vals, labels) - coordinates and word labels
    """
    num_dimensions = 2

    vectors = np.asarray(wv.vectors)
    labels = wv.index_to_key

    tsne = TSNE(n_components=num_dimensions, random_state=0)
    vectors = tsne.fit_transform(vectors)

    x_vals = [v[0] for v in vectors]
    y_vals = [v[1] for v in vectors]

    return x_vals, y_vals, labels


def plot_with_matplotlib(x_vals, y_vals, labels, words_to_plot):
    """
    Visualize word embeddings in 2D space.

    Args:
        x_vals: X coordinates from reduce_dimensions
        y_vals: Y coordinates from reduce_dimensions
        labels: Word labels from reduce_dimensions
        words_to_plot: List of words to highlight in the plot
    """
    plt.figure(figsize=(12, 12))
    plt.scatter(x_vals, y_vals, alpha=0.5)

    for word in words_to_plot:
        if word in labels:
            i = labels.index(word)
            print(f"Plotting '{word}' at ({x_vals[i]:.2f}, {y_vals[i]:.2f})")
            plt.annotate(word, (x_vals[i], y_vals[i]))
        else:
            print(f"'{word}' not found in vocabulary")

    plt.title("Word Embeddings Visualization (t-SNE)")
    plt.xlabel("Dimension 1")
    plt.ylabel("Dimension 2")
    plt.show()
