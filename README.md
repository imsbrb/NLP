# Natural Language Processing (CS4063)

A repository of assignments, implementations, and reports for the **Natural Language Processing** course at FAST University. Each assignment covers a core NLP concept, implemented from scratch using Python and standard ML libraries.

---

## Table of Contents

- [What is NLP?](#what-is-nlp)
- [Core Concepts](#core-concepts)
- [Tech Stack](#tech-stack)
- [Repository Structure](#repository-structure)
- [Assignments](#assignments)
  - [Assignment 1 — Text Similarity and Word Representations](#assignment-1--text-similarity-and-word-representations)
- [How to Run](#how-to-run)
- [References](#references)

---

## What is NLP?

**Natural Language Processing (NLP)** is a subfield of Artificial Intelligence and Linguistics concerned with enabling computers to understand, interpret, and generate human language. Language is inherently ambiguous, context-dependent, and deeply structured — making it one of the hardest problems in computer science.

NLP bridges the gap between unstructured human text and the structured numerical representations that machine learning models require. At its core, NLP answers a deceptively simple question: **how do you turn words into numbers in a way that preserves meaning?**

### Why is NLP Hard?

Human language presents several fundamental challenges that make NLP non-trivial:

- **Ambiguity** — "I saw the man with the telescope" has two valid interpretations depending on who has the telescope.
- **Synonymy** — "film", "movie", and "picture" all mean the same thing but are three different strings.
- **Polysemy** — "bank" means a financial institution in one sentence and the edge of a river in another.
- **Context dependency** — "not bad" is a positive statement, not a negative one.
- **Out-of-vocabulary words** — slang, typos, brand names, and neologisms appear constantly in real-world text.
- **World knowledge** — understanding "the trophy didn't fit in the suitcase because it was too big" requires knowing what "it" refers to.

### The Two Paradigms: Sparse vs Dense Representations

The central challenge of NLP is **text representation** — converting words and documents into vectors that machines can compute on. Two major paradigms exist:

| | Sparse Representations | Dense Representations |
|---|---|---|
| **Example** | TF-IDF, Bag-of-Words | Word2Vec, GloVe, BERT |
| **Vector size** | Vocabulary-sized (50,000+ dims) | Fixed small size (100–768 dims) |
| **Most values** | Zero | Non-zero |
| **Captures synonyms** | No | Yes |
| **Requires training** | No (count-based) | Yes (neural) |
| **Interpretable** | Yes — each dim is a word | No — dims have no direct meaning |

Modern NLP has shifted heavily toward dense representations and large pre-trained language models (LLMs), but understanding sparse methods is foundational — they remain competitive in many domain-specific tasks and are the building blocks upon which deep learning NLP is explained.

---

## Core Concepts

The following concepts appear across multiple assignments in this repository:

**Text Preprocessing** — The pipeline that converts raw text into clean, normalised tokens: HTML removal, lowercasing, stopword filtering, stemming/lemmatization, and tokenization.

**TF-IDF (Term Frequency–Inverse Document Frequency)** — A statistical measure that weighs how important a word is to a document relative to a corpus. Words frequent in one document but rare across the corpus score highest.

**Cosine Similarity** — The standard metric for comparing text vectors. Measures the angle between two vectors rather than their magnitude, making it robust to document length differences.

**Word Embeddings** — Dense vector representations of words learned from large corpora. Words appearing in similar contexts receive similar vectors, encoding semantic relationships numerically.

**Word2Vec** — A neural architecture for learning word embeddings. Comes in two variants: CBOW (predicts a word from its context) and Skip-gram (predicts context words from a single word).

**Fuzzy String Matching** — A family of techniques for approximate string comparison, useful when exact matches fail due to typos, abbreviations, or naming variations.

---

## Tech Stack

| Library | Purpose |
|---|---|
| `pandas` | Data loading and manipulation |
| `numpy` | Numerical arrays and matrix operations |
| `nltk` | Tokenization, stopwords, lemmatization |
| `scikit-learn` | TF-IDF vectorization, cosine similarity |
| `gensim` | Word2Vec model training |
| `matplotlib` | Visualization — bar charts, word clouds |
| `wordcloud` | Word frequency visualizations |
| `thefuzz` | Fuzzy string matching (Assignment 1, Task 5) |

All notebooks are designed to run on **Google Colab** with no local setup required.

---

## Repository Structure

```
NLP-CS4063/
│
├── README.md
│
├── Assignment_1/
│   ├── Assignment1_NLP.ipynb        # Tasks 1–4: preprocessing, TF-IDF, Word2Vec, analysis
│   ├── Task5.ipynb                  # Task 5: bank name matching with word similarity
│   └── Report_Task4.pdf             # Written comparative analysis with visualizations
│
└── (future assignments will be added here)
```

---

## Assignments

### Assignment 1 — Text Similarity and Word Representations

**CLO:** Represent documents and words as vectors for a variety of NLP tasks.

**Dataset:** [IMDb Movie Reviews](https://www.kaggle.com/) — a large corpus of user-written movie reviews, each labelled positive or negative. The reviews are highly subjective, use informal language, and contain a rich and varied vocabulary — making them an ideal testbed for semantic similarity.

**Objective:** Build a *Personalised Reading Assistant* that takes a user's free-form text input and recommends the most relevant reviews from the dataset. The system is implemented twice — once using sparse TF-IDF vectors and once using dense Word2Vec embeddings — and the two approaches are compared empirically.

---

#### Task 1 — Data Preprocessing and Exploration

**What it does:**

Raw IMDb reviews contain HTML tags, URLs, numbers, and punctuation that add noise without adding meaning. The preprocessing pipeline cleans and normalises each review through the following stages in order:

1. **HTML tag removal** — strips tags like `<br />` and `<b>` using regex
2. **URL removal** — removes `http://`, `https://`, and `www.` links
3. **Special character removal** — keeps only letters and whitespace
4. **Lowercasing** — ensures "Movie" and "movie" are treated identically
5. **Tokenization** — splits text into individual word tokens using NLTK's `word_tokenize`
6. **Stopword removal** — filters out common English words ("the", "is", "a") that carry no discriminative signal
7. **Lemmatization** — reduces words to their base form ("movies" → "movie", "running" → "run") using WordNet

**Visualizations produced:**
- Top 20 most frequent **unigrams** (single words)
- Top 20 most frequent **bigrams** (two-word sequences)
- Top 20 most frequent **trigrams** (three-word sequences)
- **Word cloud** of the most frequent terms across the entire corpus

---

#### Task 2 — TF-IDF Based Similarity

**What it does:**

Implements a recommendation function using **TF-IDF vectors** and **cosine similarity**.

**How TF-IDF works:**

For each word in each document, TF-IDF computes:

```
TF(word, doc)  = frequency of word in that document
IDF(word)      = log(total documents / documents containing word)
TF-IDF score   = TF × IDF
```

Words that appear often in a specific document but rarely across the entire corpus receive the highest scores — they are the most *distinctive* words for that document.

**How the recommender works:**
1. Fit a `TfidfVectorizer` on the entire cleaned corpus — this builds the vocabulary and computes IDF weights
2. Transform all documents into their TF-IDF vectors (a sparse matrix)
3. When a user query arrives, preprocess it with the same pipeline and call `.transform()` — **not** `.fit_transform()` — to project it into the same vector space
4. Compute cosine similarity between the query vector and all document vectors
5. Return the 5 documents with the highest similarity scores

**Key limitation:** TF-IDF cannot handle synonyms. A query for "emotional movie" will miss reviews that use "moving" or "tear-jerker" — words absent from the query but semantically identical.

---

#### Task 3 — Word Embeddings Based Similarity

**What it does:**

Implements the same recommendation system using **Word2Vec embeddings**, training both CBOW and Skip-gram models directly on the IMDb corpus.

**Word2Vec architectures:**

| | CBOW | Skip-gram |
|---|---|---|
| **Task** | Predict center word from context | Predict context words from center word |
| **Training signal** | Averages context → smoother gradients | Multiple predictions → richer gradients |
| **Best for** | Frequent words | Rare and nuanced words |
| **Speed** | Faster | Slower |
| **Parameter** | `sg=0` | `sg=1` |

**Hyperparameters used:**
- `vector_size=100` — each word is represented as a 100-dimensional vector
- `window=5` — context window of 5 words on each side
- `min_count=1` — all words included regardless of frequency

**Document embedding:**

Since Word2Vec produces word-level vectors, documents are represented by **averaging** their word vectors:

```python
document_vector = mean([word_vector for word in document if word in vocabulary])
```

This compresses a variable-length document into a single fixed-size 100-dimensional vector. The trade-off is that word order and negation are lost in the averaging process.

**How the recommender works:**
1. Train CBOW and Skip-gram models on the preprocessed corpus
2. Pre-compute a document embedding matrix for all reviews (shape: `n_reviews × 100`)
3. Embed the query using the same average-vector method
4. Compute cosine similarity between the query vector and all document vectors
5. Return the top 5 most similar reviews for both CBOW and Skip-gram

---

#### Task 4 — Comparative Analysis

**Findings:**

Skip-gram Word2Vec consistently produces more semantically relevant recommendations than both CBOW and TF-IDF for this dataset. The bar chart below (from the report) shows cosine similarity scores for the top 5 recommendations across all three methods for the query *"A terrifying ghost story with a twist ending"*:

- **TF-IDF scores** are low (~0.3) — only reviews containing exact query words score highly
- **CBOW scores** are higher (~0.75) — semantic similarity is captured
- **Skip-gram scores** are highest (~0.85–0.9) — richer word representations for rare vocabulary

**Why Skip-gram wins on IMDb:**
Movie reviews use highly varied, subjective vocabulary. Words like "terrifying", "spine-chilling", and "unsettling" appear infrequently but are semantically central to the user's intent. Skip-gram dedicates more training computation to rare words (multiple prediction tasks per word), giving them better-quality embeddings than CBOW.

**Limitations identified:**

| Method | Limitation |
|---|---|
| TF-IDF | Cannot handle synonyms; high-dimensional sparse matrices are expensive to store and compute |
| Word2Vec (both) | Averaging loses word order and negation; out-of-vocabulary words are silently ignored |

---

#### Task 5 — Bank Name Matching with Word Similarity

**What it does:**

Improves a naive bank name matching function that uses Python's built-in `SequenceMatcher` (character-level string comparison) against a list of 120+ official European bank names.

**The problem with the naive approach:**

`SequenceMatcher` compares entire strings character by character. For the query `'Bawag bank'` vs `'BAWAG Group AG'`, the characters `' Group AG'` have no match in the query — even though `'BAWAG'` is a perfect match — causing the correct answer to score poorly.

**The improved approach — `fuzz.token_set_ratio`:**

`thefuzz`'s `token_set_ratio` operates at the **token (word) level** rather than the character level:

1. Tokenizes and sorts both strings alphabetically
2. Identifies the **intersection** — tokens present in both strings
3. Scores based on: `(intersection)` vs `(intersection + remainders)` — the shared tokens dominate the score
4. Returns the maximum across multiple pairwise comparisons

This means `'Bawag bank'` correctly matches `'BAWAG Group AG'` with a high score because `'bawag'` is recognised as the shared meaningful token, and the generic suffix `'Group AG'` is treated as a non-penalising remainder.

**Example results:**

| Query | Top Match | Score |
|---|---|---|
| `'Bawag bank'` | BAWAG Group AG | 100 |
| `'Erste'` | Erste Group Bank AG | 100 |
| `'Raiffaisen bank'` | Raiffeisen Bank International AG | 95 |

---

## How to Run

All notebooks are designed for **Google Colab**. To run:

1. Clone or download this repository
2. Upload the desired notebook to [colab.research.google.com](https://colab.research.google.com)
3. For Assignment 1 Tasks 1–4, upload `imdb_master.csv` to the Colab session storage
4. Run all cells in order (`Runtime → Run all`)

Dependencies are installed at the top of each notebook via `!pip install`.

---

## References

- Mikolov, T. et al. (2013). *Efficient Estimation of Word Representations in Vector Space.* arXiv:1301.3781
- Ramos, J. (2003). *Using TF-IDF to Determine Word Relevance in Document Queries.*
- Bird, S., Klein, E., & Loper, E. (2009). *Natural Language Processing with Python.* O'Reilly Media.
- Řehůřek, R. & Sojka, P. (2010). *Software Framework for Topic Modelling with Large Corpora.* (Gensim)
- NLTK Documentation: [nltk.org](https://www.nltk.org)
- Scikit-learn Documentation: [scikit-learn.org](https://scikit-learn.org)

---

*This repository will be updated as new assignments are completed throughout the course.*
