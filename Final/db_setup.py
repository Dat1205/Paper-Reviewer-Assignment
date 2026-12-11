import json
import os
import re
import sqlite3
import urllib.request
import numpy as np
from scipy import sparse

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "conference_dss.db")
CACHE_DIR = os.path.join(BASE_DIR, "hf_cache")

HF_DATASET = "Reviewerly/RottenReviews"
HF_ROWS_URL = "https://datasets-server.huggingface.co/rows"

STOPWORDS = {
    "a", "an", "the", "and", "or", "of", "in", "on", "at", "to", "for", "with",
    "by", "from", "as", "is", "are", "was", "were", "be", "been", "being",
    "that", "this", "these", "those", "it", "its", "we", "our", "using", "based",
    "via", "into", "over", "between", "among", "through", "during", "within",
    "can", "may", "also", "such", "more", "most", "which", "who", "how", "what",
    "paper", "study", "research", "approach", "method", "methods", "analysis",
    "results", "data", "system", "systems", "model", "models", "reviewer", "expertise",
}


def create_schema(conn: sqlite3.Connection) -> None:
    """Create SQLite schema matching the ERD and Relational Schema."""
    cur = conn.cursor()
    cur.executescript(
        """
        PRAGMA foreign_keys = ON;

        DROP TABLE IF EXISTS actual_assignments;
        DROP TABLE IF EXISTS phan_cong;
        DROP TABLE IF EXISTS run_history;
        DROP TABLE IF EXISTS score;
        DROP TABLE IF EXISTS reviewers;
        DROP TABLE IF EXISTS papers;
        DROP TABLE IF EXISTS conferences;

        CREATE TABLE conferences (
            conference_id INTEGER PRIMARY KEY,
            code TEXT NOT NULL UNIQUE,
            name TEXT NOT NULL,
            year INTEGER NOT NULL,
            description TEXT
        );

        CREATE TABLE papers (
            paper_id INTEGER PRIMARY KEY,
            conference_id INTEGER NOT NULL,
            code TEXT NOT NULL UNIQUE,
            title TEXT NOT NULL,
            topic TEXT NOT NULL,
            author TEXT NOT NULL,
            time TEXT,
            abstract TEXT,
            FOREIGN KEY (conference_id) REFERENCES conferences(conference_id)
        );

        CREATE TABLE reviewers (
            reviewer_id INTEGER PRIMARY KEY,
            conference_id INTEGER NOT NULL,
            code TEXT NOT NULL UNIQUE,
            name TEXT NOT NULL,
            expertise TEXT NOT NULL,
            default_capacity INTEGER NOT NULL,
            FOREIGN KEY (conference_id) REFERENCES conferences(conference_id)
        );

        CREATE TABLE score (
            paper_id INTEGER NOT NULL,
            reviewer_id INTEGER NOT NULL,
            similarity REAL NOT NULL,
            COI INTEGER NOT NULL CHECK (COI IN (0, 1)),
            PRIMARY KEY (paper_id, reviewer_id),
            FOREIGN KEY (paper_id) REFERENCES papers(paper_id),
            FOREIGN KEY (reviewer_id) REFERENCES reviewers(reviewer_id)
        );

        CREATE TABLE run_history (
            run_id INTEGER PRIMARY KEY AUTOINCREMENT,
            conference_id INTEGER NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            method TEXT NOT NULL,
            k1 INTEGER NOT NULL,
            k2 INTEGER NOT NULL,
            total_score REAL NOT NULL,
            load_std REAL NOT NULL,
            runtime_sec REAL NOT NULL,
            FOREIGN KEY (conference_id) REFERENCES conferences(conference_id)
        );

        CREATE TABLE phan_cong (
            run_id INTEGER NOT NULL,
            paper_id INTEGER NOT NULL,
            reviewer_id INTEGER NOT NULL,
            PRIMARY KEY (run_id, paper_id, reviewer_id),
            FOREIGN KEY (run_id) REFERENCES run_history(run_id),
            FOREIGN KEY (paper_id) REFERENCES papers(paper_id),
            FOREIGN KEY (reviewer_id) REFERENCES reviewers(reviewer_id)
        );

        CREATE TABLE actual_assignments (
            conference_id INTEGER NOT NULL,
            paper_id INTEGER NOT NULL,
            reviewer_id INTEGER NOT NULL,
            suggestion TEXT,
            PRIMARY KEY (paper_id, reviewer_id),
            FOREIGN KEY (conference_id) REFERENCES conferences(conference_id),
            FOREIGN KEY (paper_id) REFERENCES papers(paper_id),
            FOREIGN KEY (reviewer_id) REFERENCES reviewers(reviewer_id)
        );

        CREATE INDEX idx_papers_conf ON papers(conference_id);
        CREATE INDEX idx_reviewers_conf ON reviewers(conference_id);
        CREATE INDEX idx_score_coi ON score(COI, paper_id, reviewer_id);
        """
    )
    conn.commit()


def _normalize_name(name: str) -> str:
    return re.sub(r"\s+", " ", (name or "").strip()).lower()


def _tokenize(text: str) -> list[str]:
    tokens = re.findall(r"[a-z0-9]+", (text or "").lower())
    return [t for t in tokens if len(t) >= 2 and t not in STOPWORDS]


def _fetch_hf_rows(config: str, max_rows: int, use_cache: bool = True) -> list[dict]:
    """Fetch rows from Hugging Face datasets-server API with local JSON caching."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    cache_path = os.path.join(CACHE_DIR, f"{config}_{max_rows}.json")
    if use_cache and os.path.exists(cache_path):
        with open(cache_path, "r", encoding="utf-8") as f:
            return json.load(f)

    all_rows = []
    batch_size = 100
    offset = 0
    while len(all_rows) < max_rows:
        length = min(batch_size, max_rows - len(all_rows))
        url = (
            f"{HF_ROWS_URL}?dataset={HF_DATASET}&config={config}"
            f"&split=data&offset={offset}&length={length}"
        )
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        batch = [item["row"] for item in payload.get("rows", [])]
        if not batch:
            break
        all_rows.extend(batch)
        offset += len(batch)
        if len(batch) < length:
            break

    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(all_rows, f, ensure_ascii=False)
    return all_rows


def _compute_tfidf_cosine_matrix(paper_texts: list[str], reviewer_texts: list[str]) -> np.ndarray:
    """Compute TF-IDF cosine similarity matrix (n_papers x n_reviewers) using NumPy/SciPy."""
    n = len(paper_texts)
    m = len(reviewer_texts)
    if n == 0 or m == 0:
        return np.zeros((n, m), dtype=np.float64)

    all_docs = paper_texts + reviewer_texts
    vocab = {}
    doc_tokens = []
    df = {}

    for doc in all_docs:
        toks = _tokenize(doc)
        doc_tokens.append(toks)
        for t in set(toks):
            if t not in vocab:
                vocab[t] = len(vocab)
            df[t] = df.get(t, 0) + 1

    if not vocab:
        return np.zeros((n, m), dtype=np.float64)

    num_docs = len(all_docs)
    idf = np.zeros(len(vocab), dtype=np.float64)
    for t, idx in vocab.items():
        idf[idx] = np.log((1.0 + num_docs) / (1.0 + df[t])) + 1.0

    rows, cols, vals = [], [], []
    for d_idx, toks in enumerate(doc_tokens):
        if not toks:
            continue
        counts = {}
        for t in toks:
            counts[t] = counts.get(t, 0) + 1
        max_tf = max(counts.values())
        for t, c in counts.items():
            c_idx = vocab[t]
            tf = 0.5 + 0.5 * (c / max_tf)
            rows.append(d_idx)
            cols.append(c_idx)
            vals.append(tf * idf[c_idx])

    X = sparse.csr_matrix((vals, (rows, cols)), shape=(num_docs, len(vocab)), dtype=np.float64)
    # L2 normalize rows
    norms = sparse.linalg.norm(X, axis=1)
    norms[norms == 0] = 1.0
    X_norm = X.multiply(1.0 / norms[:, np.newaxis]).tocsr()

    P = X_norm[:n]
    R = X_norm[n:]
    sim_mat = (P @ R.T).toarray()
    return np.clip(np.round(sim_mat, 4), 0.0, 1.0)


def _extract_swj_records(raw_rows: list[dict], max_papers: int = 300) -> tuple[list[dict], dict[str, dict], list[tuple]]:
    """Extract clean papers, reviewers, and actual assignments from SemanticWebJournal."""
    papers = []
    reviewers_map: dict[str, dict] = {}
    actuals = []
    seen_titles = set()

    for row in raw_rows:
        if len(papers) >= max_papers:
            break
        title = (row.get("title") or "").strip()
        if not title:
            continue
        norm_title = _normalize_name(title)
        if norm_title in seen_titles:
            continue

        revs = row.get("reviews") or []
        valid_revs = []
        for rv in revs:
            rname = (rv.get("reviewer") or "").strip()
            if not rname or rname.lower() == "anonymous":
                continue
            valid_revs.append((rname, (rv.get("suggestion") or "").strip()))

        if not valid_revs:
            continue

        seen_titles.add(norm_title)
        authors = row.get("authors") or []
        author_str = ", ".join(a.strip() for a in authors if a and a.strip()) or "Unknown"
        abstract = (row.get("abstract") or "").strip()
        p_type = (row.get("type") or "Article").strip()
        p_date = (row.get("date") or "").strip()

        p_idx = len(papers)
        papers.append({
            "code": f"SWJ{p_idx + 1:03d}",
            "title": title,
            "topic": p_type,
            "author": author_str,
            "authors_list": [a.strip() for a in authors if a and a.strip()],
            "time": p_date,
            "abstract": abstract,
        })

        for rname, suggestion in valid_revs:
            rkey = _normalize_name(rname)
            if rkey not in reviewers_map:
                reviewers_map[rkey] = {
                    "name": rname,
                    "expertise_parts": set(),
                    "actual_count": 0,
                }
            # Build expertise profile from paper type & title keywords
            reviewers_map[rkey]["expertise_parts"].add(p_type)
            for tok in _tokenize(title)[:5]:
                reviewers_map[rkey]["expertise_parts"].add(tok)
            reviewers_map[rkey]["actual_count"] += 1
            actuals.append((p_idx, rkey, suggestion))

    return papers, reviewers_map, actuals


def _extract_f1000_records(raw_rows: list[dict], max_papers: int = 300) -> tuple[list[dict], dict[str, dict], list[tuple]]:
    """Extract clean papers, reviewers, and actual assignments from F1000Journal."""
    papers = []
    reviewers_map: dict[str, dict] = {}
    actuals = []
    seen_main = set()

    for row in raw_rows:
        if len(papers) >= max_papers:
            break
        main_url = (row.get("main") or row.get("link") or "").strip()
        if main_url in seen_main:
            continue

        paper_obj = row.get("paper") or {}
        title = (paper_obj.get("title") or "").strip()
        if not title:
            continue

        revs = row.get("reviews") or []
        valid_revs = []
        for rv in revs:
            rname = (rv.get("name") or "").strip()
            if not rname or rname.lower() == "anonymous":
                continue
            exp_list = rv.get("expertise") or []
            exp_clean = [
                re.sub(r"^Reviewer Expertise\s*", "", e, flags=re.IGNORECASE).strip()
                for e in exp_list if e and e.strip()
            ]
            valid_revs.append((rname, exp_clean, (rv.get("suggestion") or "").strip()))

        if not valid_revs:
            continue

        seen_main.add(main_url)
        authors = paper_obj.get("authors") or []
        # Deduplicate author list preserving order
        seen_a = set()
        unique_authors = []
        for a in authors:
            if a and a.strip() and a.strip() not in seen_a:
                seen_a.add(a.strip())
                unique_authors.append(a.strip())

        keywords = paper_obj.get("keywords") or []
        p_type = (paper_obj.get("type") or "Research Article").strip()
        topic_str = ", ".join(k.strip() for k in keywords if k and k.strip()) or p_type
        abstract = (paper_obj.get("abstract") or "").strip()
        p_date = (row.get("date") or "").strip()

        p_idx = len(papers)
        papers.append({
            "code": f"F1K{p_idx + 1:03d}",
            "title": title,
            "topic": topic_str,
            "author": ", ".join(unique_authors) or "Unknown",
            "authors_list": unique_authors,
            "time": p_date,
            "abstract": abstract,
        })

        for rname, exp_clean, suggestion in valid_revs:
            rkey = _normalize_name(rname)
            if rkey not in reviewers_map:
                reviewers_map[rkey] = {
                    "name": rname,
                    "expertise_parts": set(),
                    "actual_count": 0,
                }
            if exp_clean:
                for e in exp_clean:
                    reviewers_map[rkey]["expertise_parts"].add(e)
            else:
                reviewers_map[rkey]["expertise_parts"].add(topic_str)
            reviewers_map[rkey]["actual_count"] += 1
            actuals.append((p_idx, rkey, suggestion))

    return papers, reviewers_map, actuals


def build_database_from_huggingface(
    db_path: str = DB_PATH,
    max_swj_rows: int = 800,
    max_f1000_rows: int = 1000,
    max_swj_papers: int = 300,
    max_f1000_papers: int = 500,
    use_cache: bool = True,
    coi_rate: float = 0.10,
    seed: int = 42,
) -> dict:
    """
    Fetch real peer-review data from Reviewerly/RottenReviews (SemanticWebJournal & F1000Journal),
    build SQLite database matching the ERD, and compute TF-IDF similarity + COI.
    """
    swj_raw = _fetch_hf_rows("SemanticWebJournal", max_rows=max_swj_rows, use_cache=use_cache)
    f1k_raw = _fetch_hf_rows("F1000Journal", max_rows=max_f1000_rows, use_cache=use_cache)

    swj_papers, swj_revs, swj_actuals = _extract_swj_records(swj_raw, max_papers=max_swj_papers)
    f1k_papers, f1k_revs, f1k_actuals = _extract_f1000_records(f1k_raw, max_papers=max_f1000_papers)

    conn = sqlite3.connect(db_path)
    create_schema(conn)
    cur = conn.cursor()

    conferences = [
        (
            1,
            "SWJ",
            "Semantic Web Journal",
            2024,
            "Dữ liệu thực tế từ SemanticWebJournal (Reviewerly/RottenReviews) - tập ít bản ghi nhất.",
        ),
        (
            2,
            "F1000",
            "F1000Research Journal",
            2024,
            "Dữ liệu thực tế từ F1000Journal (Reviewerly/RottenReviews) - tập nhiều bản ghi nhất.",
        ),
    ]
    cur.executemany(
        "INSERT INTO conferences (conference_id, code, name, year, description) VALUES (?, ?, ?, ?, ?)",
        conferences,
    )

    stats = {}
    paper_global_id = 1
    reviewer_global_id = 1

    configs_data = [
        (1, "SWJ", swj_papers, swj_revs, swj_actuals),
        (2, "F1000", f1k_papers, f1k_revs, f1k_actuals),
    ]

    for conf_id, conf_code, papers_list, revs_map, actuals_list in configs_data:
        paper_db_ids = []
        paper_rows = []
        paper_texts = []
        paper_author_sets = []

        for p in papers_list:
            pid = paper_global_id
            paper_global_id += 1
            paper_db_ids.append(pid)
            paper_rows.append((
                pid, conf_id, p["code"], p["title"], p["topic"], p["author"], p["time"], p["abstract"]
            ))
            paper_texts.append(f"{p['title']} {p['topic']} {p['abstract']}")
            paper_author_sets.append({_normalize_name(a) for a in p["authors_list"]})

        cur.executemany(
            """
            INSERT INTO papers (paper_id, conference_id, code, title, topic, author, time, abstract)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            paper_rows,
        )

        rev_keys = list(revs_map.keys())
        rev_key_to_db_id = {}
        rev_rows = []
        rev_texts = []

        for idx, rkey in enumerate(rev_keys):
            rid = reviewer_global_id
            reviewer_global_id += 1
            rev_key_to_db_id[rkey] = rid
            rinfo = revs_map[rkey]
            exp_text = ", ".join(sorted(rinfo["expertise_parts"])) or "General Science"
            cap = max(rinfo["actual_count"] + 3, 5)
            rev_code = f"{conf_code}R{idx + 1:03d}"
            rev_rows.append((rid, conf_id, rev_code, rinfo["name"], exp_text, cap))
            rev_texts.append(exp_text)

        cur.executemany(
            """
            INSERT INTO reviewers (reviewer_id, conference_id, code, name, expertise, default_capacity)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            rev_rows,
        )

        # Compute TF-IDF similarity matrix
        sim_mat = _compute_tfidf_cosine_matrix(paper_texts, rev_texts)

        # Keep existing author-reviewer name-match COIs and add ~10% random COIs
        rng = np.random.default_rng(seed + conf_id)
        n_p, n_r = len(paper_db_ids), len(rev_keys)
        coi_matrix = (rng.random(size=(n_p, n_r)) < coi_rate).astype(int)
        for i in range(n_p):
            a_set = paper_author_sets[i]
            for j, rkey in enumerate(rev_keys):
                if rkey in a_set:
                    coi_matrix[i, j] = 1
            min_valid = min(10, n_r)
            if int(np.sum(coi_matrix[i] == 0)) < min_valid:
                zero_candidates = [j for j, rkey in enumerate(rev_keys) if rkey not in a_set]
                if zero_candidates:
                    keep_n = min(min_valid, len(zero_candidates))
                    chosen = rng.choice(zero_candidates, size=keep_n, replace=False)
                    coi_matrix[i, chosen] = 0

        score_rows = []
        coi_total = int(np.sum(coi_matrix))
        for i, pid in enumerate(paper_db_ids):
            for j, rkey in enumerate(rev_keys):
                rid = rev_key_to_db_id[rkey]
                score_rows.append((pid, rid, float(sim_mat[i, j]), int(coi_matrix[i, j])))

        cur.executemany(
            "INSERT INTO score (paper_id, reviewer_id, similarity, COI) VALUES (?, ?, ?, ?)",
            score_rows,
        )

        # Deduplicate actual assignments (paper_id, reviewer_id)
        seen_act = set()
        act_rows = []
        for p_idx, rkey, suggestion in actuals_list:
            pid = paper_db_ids[p_idx]
            rid = rev_key_to_db_id[rkey]
            if (pid, rid) not in seen_act:
                seen_act.add((pid, rid))
                act_rows.append((conf_id, pid, rid, suggestion))

        cur.executemany(
            "INSERT INTO actual_assignments (conference_id, paper_id, reviewer_id, suggestion) VALUES (?, ?, ?, ?)",
            act_rows,
        )

        stats[conf_code] = {
            "papers": len(paper_rows),
            "reviewers": len(rev_rows),
            "pairs": len(score_rows),
            "coi": coi_total,
            "actual_assignments": len(act_rows),
        }

    conn.commit()
    conn.close()
    return stats


def get_conferences(db_path: str = DB_PATH) -> list[tuple]:
    if not os.path.exists(db_path):
        build_database_from_huggingface(db_path)
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute("SELECT conference_id, code, name, year, description FROM conferences ORDER BY conference_id")
    rows = cur.fetchall()
    conn.close()
    return rows


def load_valid_data_from_db(conference_id: int = 1, db_path: str = DB_PATH) -> dict:
    """Load papers, reviewers, valid (COI=0) pairs, and actual assignments for a conference."""
    if not os.path.exists(db_path):
        build_database_from_huggingface(db_path)

    conn = sqlite3.connect(db_path)
    cur = conn.cursor()

    cur.execute(
        """
        SELECT paper_id, code, title, topic, author, time, abstract
        FROM papers
        WHERE conference_id = ?
        ORDER BY paper_id
        """,
        (conference_id,),
    )
    papers = cur.fetchall()

    cur.execute(
        """
        SELECT reviewer_id, code, name, expertise, default_capacity
        FROM reviewers
        WHERE conference_id = ?
        ORDER BY reviewer_id
        """,
        (conference_id,),
    )
    reviewers = cur.fetchall()

    cur.execute(
        """
        SELECT s.paper_id, s.reviewer_id, s.similarity
        FROM score s
        JOIN papers p ON p.paper_id = s.paper_id
        WHERE p.conference_id = ? AND s.COI = 0
        ORDER BY s.paper_id, s.reviewer_id
        """,
        (conference_id,),
    )
    valid_pairs = cur.fetchall()

    cur.execute(
        """
        SELECT COUNT(*)
        FROM score s
        JOIN papers p ON p.paper_id = s.paper_id
        WHERE p.conference_id = ? AND s.COI = 1
        """,
        (conference_id,),
    )
    coi_count = cur.fetchone()[0]

    cur.execute(
        """
        SELECT paper_id, reviewer_id, suggestion
        FROM actual_assignments
        WHERE conference_id = ?
        ORDER BY paper_id, reviewer_id
        """,
        (conference_id,),
    )
    actual_rows = cur.fetchall()
    actual_by_paper: dict[int, list[tuple[int, str]]] = {}
    for pid, rid, sug in actual_rows:
        actual_by_paper.setdefault(pid, []).append((rid, sug or ""))

    conn.close()
    return {
        "conference_id": conference_id,
        "papers": papers,
        "reviewers": reviewers,
        "valid_pairs": valid_pairs,
        "coi_count": coi_count,
        "actual_by_paper": actual_by_paper,
        "actual_total": len(actual_rows),
    }


def query_table_preview(
    table_name: str,
    search_text: str = "",
    limit: int = 300,
    offset: int = 0,
    db_path: str = DB_PATH,
) -> tuple[list[str], list[tuple], int]:
    """Safely query a table in SQLite for the DB Viewer tab."""
    allowed = {
        "conferences",
        "papers",
        "reviewers",
        "score",
        "run_history",
        "phan_cong",
        "actual_assignments",
    }
    if table_name not in allowed:
        raise ValueError(f"Bảng không hợp lệ: {table_name}")

    conn = sqlite3.connect(db_path)
    cur = conn.cursor()

    if table_name == "score":
        base_select = """
            SELECT p.code AS ma_bai, r.code AS ma_cg, s.similarity AS similarity, s.COI AS COI
            FROM score s
            JOIN papers p ON p.paper_id = s.paper_id
            JOIN reviewers r ON r.reviewer_id = s.reviewer_id
        """
        count_sql = """
            SELECT COUNT(*)
            FROM score s
            JOIN papers p ON p.paper_id = s.paper_id
            JOIN reviewers r ON r.reviewer_id = s.reviewer_id
        """
        where = ""
        params = []
        if search_text.strip():
            q = f"%{search_text.strip()}%"
            where = " WHERE p.code LIKE ? OR r.code LIKE ?"
            params = [q, q]
        total = cur.execute(count_sql + where, params).fetchone()[0]
        cur.execute(
            base_select + where + " ORDER BY s.paper_id, s.reviewer_id LIMIT ? OFFSET ?",
            params + [limit, offset],
        )
        cols = [d[0] for d in cur.description]
        rows = cur.fetchall()
    else:
        cur.execute(f"PRAGMA table_info({table_name})")
        cols = [row[1] for row in cur.fetchall()]
        where = ""
        params = []
        if search_text.strip():
            q = f"%{search_text.strip()}%"
            where = " WHERE " + " OR ".join(f"CAST({c} AS TEXT) LIKE ?" for c in cols)
            params = [q] * len(cols)
        total = cur.execute(f"SELECT COUNT(*) FROM {table_name}" + where, params).fetchone()[0]
        cur.execute(f"SELECT * FROM {table_name}" + where + " LIMIT ? OFFSET ?", params + [limit, offset])
        rows = cur.fetchall()

    conn.close()
    return cols, rows, total


def load_coi_pairs_for_papers(paper_ids: list[int], db_path: str = DB_PATH) -> set[tuple[int, int]]:
    """Load (paper_id, reviewer_id) with COI=1 for a small subset of papers."""
    if not paper_ids:
        return set()
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    placeholders = ",".join("?" for _ in paper_ids)
    cur.execute(
        f"SELECT paper_id, reviewer_id FROM score WHERE COI = 1 AND paper_id IN ({placeholders})",
        paper_ids,
    )
    res = {(r[0], r[1]) for r in cur.fetchall()}
    conn.close()
    return res


def save_run_result(
    conference_id: int,
    method: str,
    k1: int,
    k2: int,
    total_score: float,
    load_std: float,
    runtime_sec: float,
    assignment_list: list,
    db_path: str = DB_PATH,
) -> int:
    """Persist solver run and phan_cong into SQLite."""
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO run_history (conference_id, method, k1, k2, total_score, load_std, runtime_sec)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (conference_id, method, k1, k2, total_score, load_std, runtime_sec),
    )
    run_id = cur.lastrowid
    cur.executemany(
        "INSERT INTO phan_cong (run_id, paper_id, reviewer_id) VALUES (?, ?, ?)",
        [(run_id, p_id, r_id) for (p_id, r_id, _sim) in assignment_list],
    )
    conn.commit()
    conn.close()
    return run_id


if __name__ == "__main__":
    stats = build_database_from_huggingface()
    print("Built database from Hugging Face:", stats)
