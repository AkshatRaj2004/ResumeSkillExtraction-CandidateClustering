

from typing import List, Tuple

import pandas as pd
import streamlit as st

import utils


st.set_page_config(
    page_title="Resume NLP Clustering",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)


def parse_uploaded_files(files) -> List[Tuple[str, str]]:
    """Return list of (display_name, raw_text) from Streamlit file uploader."""
    out: List[Tuple[str, str]] = []
    if not files:
        return out
    for f in files:
        name = getattr(f, "name", "resume.txt")
        raw = f.getvalue().decode("utf-8", errors="replace")
        out.append((name, raw))
    return out


def parse_pasted_block(block: str) -> List[Tuple[str, str]]:
   
    block = (block or "").strip()
    if not block:
        return []

    chunks = [c.strip() for c in block.split("\n---\n") if c.strip()]
    if len(chunks) == 1 and "\n---" in block:
        chunks = [c.strip() for c in block.split("\n---") if c.strip()]

    results: List[Tuple[str, str]] = []
    for i, chunk in enumerate(chunks, start=1):
        lines = chunk.splitlines()
        title = f"Resume {i} (pasted)"
        if lines and lines[0].lower().startswith("title:"):
            title = lines[0].split(":", 1)[1].strip() or title
            chunk = "\n".join(lines[1:]).strip()
        results.append((title, chunk))
    return results


def main() -> None:
    st.title("Resume Skill Extraction and Candidate Clustering")
    st.markdown(
        """
        **NLP + unsupervised learning (TF-IDF + K-Means)** on multiple resumes.
        Upload `.txt` files and/or paste text below, then click **Analyze Resumes**.
        """
    )

    with st.sidebar:
        st.header("Settings")
        use_elbow = st.checkbox("Auto-pick K (Elbow method)", value=True)
        manual_k = st.slider(
            "Number of clusters (if elbow off)",
            min_value=2,
            max_value=10,
            value=3,
        )
        top_skills_chart = st.slider("Top N skills in bar chart", 5, 30, 15)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("1. Upload resumes (.txt)")
        uploaded = st.file_uploader(
            "Multiple files allowed",
            type=["txt"],
            accept_multiple_files=True,
        )
    with col2:
        st.subheader("2. Or paste resume text")
        st.caption("Separate multiple resumes with a line containing only `---`. Optional first line: `Title: My Name`.")
        pasted = st.text_area("Pasted resumes", height=220, placeholder="Title: Alice\nPython, SQL, machine learning...\n---\nTitle: Bob\nReact, JavaScript...")

    analyze = st.button("Analyze Resumes", type="primary")

    if not analyze:
        st.info("Configure inputs and press **Analyze Resumes** to see skills and clusters.")
        return

    # Collect (name, raw_text)
    pairs: List[Tuple[str, str]] = []
    pairs.extend(parse_uploaded_files(uploaded))
    pairs.extend(parse_pasted_block(pasted))

    # Deduplicate by name if needed
    seen_names = set()
    unique_pairs: List[Tuple[str, str]] = []
    for name, text in pairs:
        base = name
        n = 1
        while name in seen_names:
            n += 1
            name = f"{base} ({n})"
        seen_names.add(name)
        if text.strip():
            unique_pairs.append((name, text))

    if len(unique_pairs) < 2:
        st.warning("Please provide **at least two** non-empty resumes (files and/or pasted blocks).")
        return

    names = [p[0] for p in unique_pairs]
    raw_texts = [p[1] for p in unique_pairs]

    with st.spinner("Preprocessing and extracting skills..."):
        preprocessed = [utils.preprocess_text(t) for t in raw_texts]
        skills_per = [utils.extract_skills(t) for t in raw_texts]

    st.subheader("Extracted skills (per resume)")
    skill_df = pd.DataFrame(
        {"Resume": names, "Detected skills": [", ".join(s) if s else "—" for s in skills_per]}
    )
    st.dataframe(skill_df, use_container_width=True, hide_index=True)

    with st.spinner("Building TF-IDF vectors and clustering..."):
        X, _vectorizer = utils.build_tfidf_matrix(preprocessed)
        n_docs = X.shape[0]

        if use_elbow:
            k_min, k_max = 2, min(10, max(2, n_docs - 1))
            ks, inertias = utils.compute_inertia_curve(X, k_min=k_min, k_max=k_max)
            k_opt = utils.pick_k_from_elbow(ks, inertias)
            n_clusters = k_opt
        else:
            ks, inertias = utils.compute_inertia_curve(X, k_min=2, k_max=min(10, max(2, n_docs - 1)))
            n_clusters = min(manual_k, n_docs)

        labels = utils.cluster_resumes(X, n_clusters=n_clusters)
        result_df, cluster_counts, cluster_labels, summary_df = utils.cluster_top_skills(
            names, labels, skills_per, top_n=10
        )
        sim_matrix = utils.pairwise_similarity_matrix(X)
        skill_freq = utils.skill_frequency_chart_data(skills_per)

    st.subheader("Clustering")
    c_a, c_b = st.columns([1, 1])
    with c_a:
        st.metric("Number of resumes", n_docs)
        st.metric("Clusters (K)", n_clusters)
        if use_elbow:
            st.caption(f"Elbow suggested **K = {n_clusters}** (you can turn off auto-K in the sidebar).")
    with c_b:
        elbow_df = pd.DataFrame({"K": ks, "Inertia": inertias})
        st.line_chart(elbow_df.set_index("K"))

    st.subheader("Cluster assignments")
    show_df = result_df.copy()
    show_df["Suggested cluster theme"] = show_df["Cluster"].map(cluster_labels)
    st.dataframe(show_df, use_container_width=True, hide_index=True)

    st.subheader("Cluster summary (auto labels + top skills)")
    st.dataframe(summary_df, use_container_width=True, hide_index=True)

    st.subheader("Resume similarity (cosine on TF-IDF)")
    sim_df = pd.DataFrame(sim_matrix, index=names, columns=names)
    st.dataframe(sim_df.round(3), use_container_width=True)

    if not skill_freq.empty:
        st.subheader("Skill frequency (all resumes)")
        chart_data = skill_freq.head(top_skills_chart)
        st.bar_chart(chart_data)

    with st.expander("Technical notes"):
        st.write(
            "- Preprocessing: lowercase, tokenize (NLTK), English stopwords removed, punctuation stripped.\n"
            "- Skills: dictionary match on original text (phrase-aware).\n"
            "- Vectors: TF-IDF (1–2 grams) on preprocessed text.\n"
            "- Clustering: K-Means; optional elbow picks K by maximum perpendicular distance to the inertia line."
        )


if __name__ == "__main__":
    main()
