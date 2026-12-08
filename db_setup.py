import os
import sqlite3
import numpy as np

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "conference_dss.db")

TOPICS = [
    "Machine Learning",
    "Natural Language Processing",
    "Computer Vision",
    "Data Mining",
    "Operations Research",
    "Decision Support Systems",
    "Cybersecurity",
    "Distributed Systems",
    "Software Engineering",
    "Knowledge Graphs",
]

TITLE_TEMPLATES = [
    "Ứng dụng {t1} trong {t2}",
    "Tối ưu hóa mô hình {t1} kết hợp {t2}",
    "Phân tích và đánh giá hệ thống {t1}",
    "Phương pháp mới cho bài toán {t1} và {t2}",
    "Xây dựng kiến trúc {t1} hướng {t2}",
]

LAST_NAMES = ["Nguyễn", "Trần", "Lê", "Phạm", "Hoàng", "Huỳnh", "Phan", "Vũ", "Đặng", "Bùi", "Đỗ", "Hồ"]
MIDDLE_NAMES = ["Văn", "Thị", "Minh", "Đức", "Ngọc", "Hoài", "Khánh", "Quốc", "Anh", "Thu"]
FIRST_NAMES = ["An", "Bình", "Cường", "Dũng", "Giang", "Hà", "Hải", "Hùng", "Huyền", "Linh", "Long", "Mai", "Nam", "Phương", "Quân", "Trang", "Tuấn", "Việt"]
TITLES = ["TS.", "PGS.TS.", "GS.TS.", "ThS."]


def create_schema(conn: sqlite3.Connection) -> None:
    cur = conn.cursor()
    cur.executescript(
        """
        DROP TABLE IF EXISTS assignments;
        DROP TABLE IF EXISTS run_history;
        DROP TABLE IF EXISTS paper_reviewer_scores;
        DROP TABLE IF EXISTS papers;
        DROP TABLE IF EXISTS reviewers;

        CREATE TABLE papers (
            paper_id INTEGER PRIMARY KEY,
            code TEXT NOT NULL UNIQUE,
            title TEXT NOT NULL,
            topic TEXT NOT NULL
        );

        CREATE TABLE reviewers (
            reviewer_id INTEGER PRIMARY KEY,
            code TEXT NOT NULL UNIQUE,
            name TEXT NOT NULL,
            expertise TEXT NOT NULL,
            default_capacity INTEGER NOT NULL
        );

        CREATE TABLE paper_reviewer_scores (
            paper_id INTEGER NOT NULL,
            reviewer_id INTEGER NOT NULL,
            similarity REAL NOT NULL,
            coi INTEGER NOT NULL CHECK (coi IN (0, 1)),
            PRIMARY KEY (paper_id, reviewer_id),
            FOREIGN KEY (paper_id) REFERENCES papers(paper_id),
            FOREIGN KEY (reviewer_id) REFERENCES reviewers(reviewer_id)
        );

        CREATE TABLE run_history (
            run_id INTEGER PRIMARY KEY AUTOINCREMENT,
            method TEXT NOT NULL,
            k1 INTEGER NOT NULL,
            k2 INTEGER NOT NULL,
            total_score REAL NOT NULL,
            load_std REAL NOT NULL,
            runtime_sec REAL NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE assignments (
            run_id INTEGER NOT NULL,
            paper_id INTEGER NOT NULL,
            reviewer_id INTEGER NOT NULL,
            similarity REAL NOT NULL,
            PRIMARY KEY (run_id, paper_id, reviewer_id),
            FOREIGN KEY (run_id) REFERENCES run_history(run_id),
            FOREIGN KEY (paper_id) REFERENCES papers(paper_id),
            FOREIGN KEY (reviewer_id) REFERENCES reviewers(reviewer_id)
        );

        CREATE INDEX idx_scores_coi ON paper_reviewer_scores(coi, paper_id, reviewer_id);
        """
    )
    conn.commit()


def jaccard_similarity(set_a: set, set_b: set) -> float:
    """Compute S_ij = |T(p_i) ∩ T(r_j)| / |T(p_i) ∪ T(r_j)|."""
    union_len = len(set_a | set_b)
    if union_len == 0:
        return 0.0
    return round(len(set_a & set_b) / union_len, 4)


def generate_dataset(
    db_path: str = DB_PATH,
    num_papers: int = 500,
    num_reviewers: int = 100,
    coi_rate: float = 0.10,
    seed: int | None = 42,
) -> dict:
    """
    Generate a simulated conference dataset with 500 papers (multi-topic),
    100 reviewers (multi-expertise), Jaccard S_ij, and random COI stored in SQLite.
    """
    rng = np.random.default_rng(seed)
    conn = sqlite3.connect(db_path)
    create_schema(conn)
    cur = conn.cursor()

    # 1. Insert 500 papers with 1-3 topics each
    paper_topic_sets = []
    papers_data = []
    for i in range(num_papers):
        k_topics = int(rng.integers(1, 4))
        chosen = list(rng.choice(TOPICS, size=k_topics, replace=False))
        paper_topic_sets.append(set(chosen))
        if len(chosen) == 1:
            title = f"Nghiên cứu chuyên sâu về {chosen[0]} (#{i + 1})"
        else:
            tmpl = TITLE_TEMPLATES[int(rng.integers(0, len(TITLE_TEMPLATES)))]
            title = f"{tmpl.format(t1=chosen[0], t2=chosen[1])} (#{i + 1})"
        papers_data.append((i + 1, f"P{i + 1:03d}", title, ", ".join(chosen)))

    cur.executemany(
        "INSERT INTO papers (paper_id, code, title, topic) VALUES (?, ?, ?, ?)",
        papers_data,
    )

    # 2. Insert 100 reviewers with realistic names and 2-4 expertise areas each
    reviewer_exp_sets = []
    default_caps = rng.integers(12, 22, size=num_reviewers)
    reviewers_data = []
    for j in range(num_reviewers):
        k_exp = int(rng.integers(2, 5))
        chosen = list(rng.choice(TOPICS, size=k_exp, replace=False))
        reviewer_exp_sets.append(set(chosen))
        title_prefix = TITLES[int(rng.integers(0, len(TITLES)))]
        full_name = (
            f"{title_prefix} "
            f"{LAST_NAMES[int(rng.integers(0, len(LAST_NAMES)))]} "
            f"{MIDDLE_NAMES[int(rng.integers(0, len(MIDDLE_NAMES)))]} "
            f"{FIRST_NAMES[int(rng.integers(0, len(FIRST_NAMES)))]}"
        )
        reviewers_data.append(
            (j + 1, f"R{j + 1:03d}", full_name, ", ".join(chosen), int(default_caps[j]))
        )

    cur.executemany(
        "INSERT INTO reviewers (reviewer_id, code, name, expertise, default_capacity) VALUES (?, ?, ?, ?, ?)",
        reviewers_data,
    )

    # 3. Compute Jaccard S_ij = |T(p_i) ∩ T(r_j)| / |T(p_i) ∪ T(r_j)| and random COI_ij
    coi_matrix = (rng.random(size=(num_papers, num_reviewers)) < coi_rate).astype(int)
    for i in range(num_papers):
        if np.sum(coi_matrix[i] == 0) < 10:
            idx = rng.choice(num_reviewers, size=10, replace=False)
            coi_matrix[i, idx] = 0

    scores_data = []
    for i in range(num_papers):
        t_p = paper_topic_sets[i]
        for j in range(num_reviewers):
            sim = jaccard_similarity(t_p, reviewer_exp_sets[j])
            scores_data.append((i + 1, j + 1, sim, int(coi_matrix[i, j])))

    cur.executemany(
        "INSERT INTO paper_reviewer_scores (paper_id, reviewer_id, similarity, coi) VALUES (?, ?, ?, ?)",
        scores_data,
    )
    conn.commit()
    conn.close()

    return {
        "num_papers": num_papers,
        "num_reviewers": num_reviewers,
        "total_pairs": num_papers * num_reviewers,
        "coi_count": int(np.sum(coi_matrix)),
        "valid_pairs": int(num_papers * num_reviewers - np.sum(coi_matrix)),
    }


def load_valid_data_from_db(db_path: str = DB_PATH) -> dict:
    """
    Load papers, reviewers, and ONLY valid (COI = 0) pairs directly from SQLite.
    COI is already stored and filtered in the database.
    """
    if not os.path.exists(db_path):
        generate_dataset(db_path)

    conn = sqlite3.connect(db_path)
    cur = conn.cursor()

    cur.execute("SELECT paper_id, code, title, topic FROM papers ORDER BY paper_id")
    papers = cur.fetchall()

    cur.execute("SELECT reviewer_id, code, name, expertise, default_capacity FROM reviewers ORDER BY reviewer_id")
    reviewers = cur.fetchall()

    cur.execute(
        """
        SELECT paper_id, reviewer_id, similarity
        FROM paper_reviewer_scores
        WHERE coi = 0
        ORDER BY paper_id, reviewer_id
        """
    )
    valid_pairs = cur.fetchall()

    cur.execute("SELECT COUNT(*) FROM paper_reviewer_scores WHERE coi = 1")
    coi_count = cur.fetchone()[0]

    conn.close()

    return {
        "papers": papers,
        "reviewers": reviewers,
        "valid_pairs": valid_pairs,
        "coi_count": coi_count,
    }


def query_table_preview(
    table_name: str,
    search_text: str = "",
    limit: int = 300,
    offset: int = 0,
    db_path: str = DB_PATH,
) -> tuple[list[str], list[tuple], int]:
    """Safely query a table in SQLite for the DB Viewer tab."""
    allowed = {"papers", "reviewers", "paper_reviewer_scores", "run_history", "assignments"}
    if table_name not in allowed:
        raise ValueError(f"Bảng không hợp lệ: {table_name}")

    conn = sqlite3.connect(db_path)
    cur = conn.cursor()

    if table_name == "paper_reviewer_scores":
        base_select = """
            SELECT p.code AS ma_bai, r.code AS ma_cg, s.similarity AS S_ij, s.coi AS COI
            FROM paper_reviewer_scores s
            JOIN papers p ON p.paper_id = s.paper_id
            JOIN reviewers r ON r.reviewer_id = s.reviewer_id
        """
        count_sql = """
            SELECT COUNT(*)
            FROM paper_reviewer_scores s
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
        cur.execute(base_select + where + " ORDER BY s.paper_id, s.reviewer_id LIMIT ? OFFSET ?", params + [limit, offset])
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
    """Load (paper_id, reviewer_id) with COI=1 for a small subset of papers (for visualization)."""
    if not paper_ids:
        return set()
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    placeholders = ",".join("?" for _ in paper_ids)
    cur.execute(
        f"SELECT paper_id, reviewer_id FROM paper_reviewer_scores WHERE coi = 1 AND paper_id IN ({placeholders})",
        paper_ids,
    )
    res = {(r[0], r[1]) for r in cur.fetchall()}
    conn.close()
    return res


def save_run_result(
    method: str,
    k1: int,
    k2: int,
    total_score: float,
    load_std: float,
    runtime_sec: float,
    assignment_list: list,
    db_path: str = DB_PATH,
) -> int:
    """Persist solver run and assignments into SQLite."""
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO run_history (method, k1, k2, total_score, load_std, runtime_sec)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (method, k1, k2, total_score, load_std, runtime_sec),
    )
    run_id = cur.lastrowid
    cur.executemany(
        "INSERT INTO assignments (run_id, paper_id, reviewer_id, similarity) VALUES (?, ?, ?, ?)",
        [(run_id, p_id, r_id, sim) for (p_id, r_id, sim) in assignment_list],
    )
    conn.commit()
    conn.close()
    return run_id


if __name__ == "__main__":
    stats = generate_dataset()
    print("Generated dataset:", stats)
