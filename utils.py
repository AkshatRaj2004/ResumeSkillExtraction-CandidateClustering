"""
NLP preprocessing, skill extraction, TF-IDF vectorization, and K-Means clustering
for resume analysis. Beginner-friendly with clear function boundaries.
"""

import re
import string
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# NLTK: download stopwords once at import (safe for repeated Streamlit reruns)
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

try:
    stopwords.words("english")
except LookupError:
    nltk.download("stopwords", quiet=True)
    nltk.download("punkt", quiet=True)
    nltk.download("punkt_tab", quiet=True)


# ---------------------------------------------------------------------------
# Predefined skill dictionary (multi-word first for greedy matching)
# ---------------------------------------------------------------------------
SKILL_DICTIONARY: List[str] = [
    # Data / ML
    "machine learning",
    "deep learning",
    "natural language processing",
    "computer vision",
    "data analysis",
    "data engineering",
    "data science",
    "big data",
    "apache spark",
    "power bi",
    "tableau",
    "tensorflow",
    "pytorch",
    "scikit-learn",
    "keras",
    "nlp",
    "statistics",
    "a/b testing",
    # Cloud / DevOps-ish (skills often on resumes; keep light)
    "amazon web services",
    "microsoft azure",
    "google cloud platform",
    "docker",
    "kubernetes",
    # Web / mobile
    "react",
    "angular",
    "vue.js",
    "node.js",
    "express.js",
    "django",
    "flask",
    "fastapi",
    "html",
    "css",
    "javascript",
    "typescript",
    "bootstrap",
    "rest api",
    "graphql",
    "mongodb",
    "postgresql",
    "mysql",
    "redis",
    "android",
    "ios",
    "swift",
    "kotlin",
    # Languages / DB
    "python",
    "java",
    "c++",
    "c#",
    "go",
    "rust",
    "ruby",
    "php",
    "scala",
    "r",
    "sql",
    "nosql",
    "elasticsearch",
    # General
    "git",
    "linux",
    "agile",
    "project management",
    "leadership",
    "communication",
]


def preprocess_text(text: str) -> str:
    """
    NLP preprocessing: lowercase, remove punctuation/special chars,
    tokenize, remove stopwords, return space-joined clean text for TF-IDF.
    """
    if not text or not str(text).strip():
        return ""

    text = str(text).lower()
    # Keep letters, numbers, spaces (handles emails, bullets, etc.)
    text = re.sub(r"[^a-z0-9\s/+#.-]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    try:
        tokens = word_tokenize(text)
    except LookupError:
        nltk.download("punkt", quiet=True)
        nltk.download("punkt_tab", quiet=True)
        tokens = word_tokenize(text)

    stops = set(stopwords.words("english"))
    # Keep short tech tokens like "c", "r" handled via dictionary; filter noise
    cleaned: List[str] = []
    for t in tokens:
        t = t.strip(string.punctuation)
        if not t or t in stops:
            continue
        if len(t) == 1 and t not in {"c", "r"}:
            continue
        cleaned.append(t)

    return " ".join(cleaned)


def extract_skills(text: str, skill_dict: Optional[List[str]] = None) -> List[str]:
    """
    Match skills from predefined dictionary against raw or preprocessed text.
    Uses normalized lowercase comparison on full text for multi-word skills.
    """
    skills = skill_dict if skill_dict is not None else SKILL_DICTIONARY
    if not text:
        return []

    haystack = str(text).lower()
    haystack_norm = re.sub(r"\s+", " ", haystack)

    found: List[str] = []
    seen = set()

    # Sort by length descending so "machine learning" wins over "learning"
    for skill in sorted(skills, key=len, reverse=True):
        pattern = re.escape(skill.lower())
        if re.search(rf"(?<![a-z0-9]){pattern}(?![a-z0-9])", haystack_norm):
            if skill not in seen:
                found.append(skill)
                seen.add(skill)

    return sorted(found, key=str.lower)


def build_tfidf_matrix(documents: List[str]) -> Tuple[np.ndarray, TfidfVectorizer]:
    """Convert list of (preprocessed) resume strings to TF-IDF matrix."""
    vectorizer = TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2),
        min_df=1,
        max_df=0.95,
    )
    X = vectorizer.fit_transform(documents)
    return X, vectorizer


def compute_inertia_curve(
    X, k_min: int = 2, k_max: int = 10
) -> Tuple[List[int], List[float]]:
    """K-Means inertia for each k (for elbow plot)."""
    n_samples = X.shape[0]
    k_max = min(k_max, max(k_min, n_samples - 1))
    ks: List[int] = []
    inertias: List[float] = []
    for k in range(k_min, k_max + 1):
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        km.fit(X)
        ks.append(k)
        inertias.append(float(km.inertia_))
    return ks, inertias


def pick_k_from_elbow(ks: List[int], inertias: List[float]) -> int:
    """
    Simple elbow: maximize distance from line (first point -> last point).
    Fallback to middle k if degenerate.
    """
    if len(ks) < 2:
        return ks[0] if ks else 2

    x = np.array(ks, dtype=float)
    y = np.array(inertias, dtype=float)
    p1 = np.array([x[0], y[0]])
    p2 = np.array([x[-1], y[-1]])
    line_vec = p2 - p1
    line_len = np.linalg.norm(line_vec) or 1.0
    line_unit = line_vec / line_len

    distances = []
    for i in range(len(x)):
        p = np.array([x[i], y[i]])
        vec = p - p1
        proj = np.dot(vec, line_unit) * line_unit
        perp = vec - proj
        distances.append(float(np.linalg.norm(perp)))

    best_idx = int(np.argmax(distances))
    return int(ks[best_idx])


def cluster_resumes(
    X,
    n_clusters: int,
) -> np.ndarray:
    """Run K-Means and return cluster label per document."""
    n_clusters = max(2, min(n_clusters, X.shape[0]))
    model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = model.fit_predict(X)
    return labels


# Keywords used to auto-label clusters from aggregated skills
CLUSTER_LABEL_KEYWORDS: List[Tuple[str, List[str]]] = [
    ("Data Science", ["data science", "machine learning", "deep learning", "nlp", "statistics", "pytorch", "tensorflow"]),
    ("Data / Analytics", ["data analysis", "sql", "tableau", "power bi", "excel", "big data"]),
    ("Backend / APIs", ["java", "python", "node.js", "django", "flask", "fastapi", "rest api", "graphql", "postgresql", "mysql"]),
    ("Frontend / Web", ["react", "angular", "vue.js", "javascript", "typescript", "html", "css", "bootstrap"]),
    ("Cloud / Platform", ["amazon web services", "microsoft azure", "google cloud platform", "kubernetes", "docker"]),
    ("Mobile", ["android", "ios", "swift", "kotlin"]),
    ("General Engineering", ["git", "linux", "agile", "c++", "go", "rust"]),
]


def label_cluster_from_skills(skill_counts: Dict[str, int]) -> str:
    """Pick a human-readable cluster name from skill frequency dict."""
    if not skill_counts:
        return "Mixed / General"

    skills_lower = {k.lower(): v for k, v in skill_counts.items()}
    best_label = "Mixed / General"
    best_score = 0

    for label, keys in CLUSTER_LABEL_KEYWORDS:
        score = sum(skills_lower.get(k, 0) for k in keys)
        if score > best_score:
            best_score = score
            best_label = label

    if best_score == 0:
        top = max(skill_counts.items(), key=lambda x: x[1])[0]
        return f"Skill focus: {top}"

    return best_label


def cluster_top_skills(
    resume_names: List[str],
    labels: np.ndarray,
    skills_per_resume: List[List[str]],
    top_n: int = 8,
) -> Tuple[pd.DataFrame, Dict[int, Dict[str, int]], Dict[int, str], pd.DataFrame]:
    """
    For each cluster, aggregate skill counts and return summary DataFrame
    plus raw counts and auto labels.
    """
    rows = []
    cluster_skill_counts: Dict[int, Dict[str, int]] = {}
    cluster_labels: Dict[int, str] = {}

    for name, lab, skills in zip(resume_names, labels, skills_per_resume):
        rows.append({"Resume": name, "Cluster": int(lab), "Skills Found": ", ".join(skills) or "—"})

    df = pd.DataFrame(rows)

    unique_clusters = sorted(df["Cluster"].unique())
    for c in unique_clusters:
        counts: Dict[str, int] = {}
        for lab, sks in zip(labels, skills_per_resume):
            if int(lab) != int(c):
                continue
            for s in sks:
                counts[s] = counts.get(s, 0) + 1
        cluster_skill_counts[int(c)] = counts
        cluster_labels[int(c)] = label_cluster_from_skills(counts)

    # Build wide summary: top skills per cluster
    summary_rows = []
    for c in unique_clusters:
        counts = cluster_skill_counts[int(c)]
        top = sorted(counts.items(), key=lambda x: (-x[1], x[0].lower()))[:top_n]
        top_str = ", ".join(f"{k} ({v})" for k, v in top) if top else "—"
        summary_rows.append(
            {
                "Cluster": int(c),
                "Auto label": cluster_labels[int(c)],
                "Top skills": top_str,
                "Resumes in cluster": int((labels == c).sum()),
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    return df, cluster_skill_counts, cluster_labels, summary_df


def pairwise_similarity_matrix(tfidf_matrix) -> np.ndarray:
    """Cosine similarity between all resume vectors (symmetric matrix)."""
    return cosine_similarity(tfidf_matrix)


def skill_frequency_chart_data(skills_per_resume: List[List[str]]) -> pd.Series:
    """Flatten all skills for bar chart."""
    all_skills: List[str] = []
    for s in skills_per_resume:
        all_skills.extend(s)
    if not all_skills:
        return pd.Series(dtype=int)
    return pd.Series(all_skills).value_counts()
