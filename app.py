import csv
import threading
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
from tkinter.scrolledtext import ScrolledText

from db_setup import (
    DB_PATH,
    generate_dataset,
    load_valid_data_from_db,
    load_coi_pairs_for_papers,
    query_table_preview,
    save_run_result,
)
from solvers import solve_ilp_lp, solve_ga_local_search


class ReviewerAssignmentApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Hệ Trợ Giúp Quyết Định - Phân Công Phản Biện Bài Báo Khoa Học")
        self.geometry("1280x820")
        self.minsize(1100, 700)

        self.db_data = None
        self.last_result = None
        self.last_capacities = None
        self.paper_rows_cache = []

        self.viz_page = 0
        self.viz_page_size = 10
        self.db_page = 0
        self.db_page_size = 300

        self._build_menu()
        self._build_ui()
        self._load_db_into_ui()
        self._refresh_db_viewer()

        self.bind("<F5>", lambda _e: self._on_run_clicked())

    def _build_menu(self):
        menubar = tk.Menu(self)

        menu_sys = tk.Menu(menubar, tearoff=0)
        menu_sys.add_command(label="Tạo lại CSDL 500 mẫu", command=self._on_regenerate_db)
        menu_sys.add_command(label="Xuất kết quả CSV...", command=self._on_export_csv)
        menu_sys.add_separator()
        menu_sys.add_command(label="Thoát", command=self.destroy)
        menubar.add_cascade(label="Hệ thống", menu=menu_sys)

        menu_algo = tk.Menu(menubar, tearoff=0)
        menu_algo.add_command(
            label="Chọn ILP/LP (Quy hoạch tuyến tính nguyên)",
            command=lambda: self._select_method("ILP"),
        )
        menu_algo.add_command(
            label="Chọn GA + Tối ưu cục bộ",
            command=lambda: self._select_method("GA"),
        )
        menu_algo.add_separator()
        menu_algo.add_command(label="Chạy phân công (F5)", command=self._on_run_clicked)
        menubar.add_cascade(label="Thuật toán", menu=menu_algo)

        menu_view = tk.Menu(menubar, tearoff=0)
        menu_view.add_command(label="Phân công theo bài báo", command=lambda: self.notebook.select(0))
        menu_view.add_command(label="Thống kê tải chuyên gia", command=lambda: self.notebook.select(1))
        menu_view.add_command(label="Trực quan phân công", command=lambda: self.notebook.select(2))
        menu_view.add_command(label="Xem Cơ sở dữ liệu", command=lambda: self.notebook.select(3))
        menubar.add_cascade(label="Màn hình", menu=menu_view)

        menu_help = tk.Menu(menubar, tearoff=0)
        menu_help.add_command(label="Thông tin mô hình & Công thức S_ij", command=self._show_about)
        menubar.add_cascade(label="Trợ giúp", menu=menu_help)

        self.config(menu=menubar)

    def _select_method(self, method_code: str):
        self.method_var.set(method_code)
        self._toggle_ga_params()

    def _show_about(self):
        messagebox.showinfo(
            "Thông tin mô hình",
            "Hệ Trợ Giúp Quyết Định Phân Công Phản Biện\n\n"
            "- Dữ liệu: 500 bài báo (1-3 chủ đề), 100 chuyên gia (2-4 lĩnh vực).\n"
            "- Độ phù hợp Jaccard: S_ij = |T(p_i) ∩ T(r_j)| / |T(p_i) ∪ T(r_j)|.\n"
            "- Ma trận COI: Sinh ngẫu nhiên (~10%) và lọc trực tiếp từ SQLite.\n"
            "- Dữ liệu riêng do người dùng nhập: K1, K2, C_j.\n"
            "- 2 chế độ giải: ILP/LP (HiGHS) và GA + Tối ưu cục bộ.",
        )

    def _build_ui(self):
        header = ttk.Frame(self, padding=(12, 8))
        header.pack(fill=tk.X)

        ttk.Label(
            header,
            text="HỆ TRỢ GIÚP QUYẾT ĐỊNH PHÂN CÔNG PHẢN BIỆN (JACCARD S_ij & 500 MẪU)",
            font=("Segoe UI", 12, "bold"),
        ).pack(side=tk.LEFT)

        self.db_status_var = tk.StringVar(value="Đang tải CSDL...")
        ttk.Label(header, textvariable=self.db_status_var, foreground="#1f4e79").pack(side=tk.RIGHT)

        paned = ttk.PanedWindow(self, orient=tk.HORIZONTAL)
        paned.pack(fill=tk.BOTH, expand=True, padx=10, pady=(0, 10))

        left_frame = ttk.Frame(paned, padding=6, width=360)
        right_frame = ttk.Frame(paned, padding=6)
        paned.add(left_frame, weight=1)
        paned.add(right_frame, weight=3)

        self._build_left_panel(left_frame)
        self._build_right_panel(right_frame)

    def _build_left_panel(self, parent):
        # 1. Method selection
        method_box = ttk.LabelFrame(parent, text="1. Chọn phương pháp giải", padding=10)
        method_box.pack(fill=tk.X, pady=(0, 8))

        self.method_var = tk.StringVar(value="ILP")
        ttk.Radiobutton(
            method_box,
            text="ILP/LP (Quy hoạch tuyến tính nguyên - HiGHS)",
            variable=self.method_var,
            value="ILP",
            command=self._toggle_ga_params,
        ).pack(anchor=tk.W, pady=2)
        ttk.Radiobutton(
            method_box,
            text="GA + Tối ưu cục bộ (Giải thuật di truyền)",
            variable=self.method_var,
            value="GA",
            command=self._toggle_ga_params,
        ).pack(anchor=tk.W, pady=2)

        self.ga_frame = ttk.Frame(method_box, padding=(18, 6, 0, 0))
        self.ga_frame.pack(fill=tk.X)

        self.pop_var = tk.StringVar(value="25")
        self.gen_var = tk.StringVar(value="40")
        self.lambda_var = tk.StringVar(value="0.05")

        ttk.Label(self.ga_frame, text="Quần thể:").grid(row=0, column=0, sticky=tk.W, pady=2)
        self.pop_entry = ttk.Entry(self.ga_frame, textvariable=self.pop_var, width=7)
        self.pop_entry.grid(row=0, column=1, padx=4, pady=2)

        ttk.Label(self.ga_frame, text="Thế hệ:").grid(row=0, column=2, sticky=tk.W, padx=(6, 0), pady=2)
        self.gen_entry = ttk.Entry(self.ga_frame, textvariable=self.gen_var, width=7)
        self.gen_entry.grid(row=0, column=3, padx=4, pady=2)

        ttk.Label(self.ga_frame, text="Cân bằng tải (λ):").grid(row=1, column=0, columnspan=2, sticky=tk.W, pady=2)
        self.lambda_entry = ttk.Entry(self.ga_frame, textvariable=self.lambda_var, width=7)
        self.lambda_entry.grid(row=1, column=2, padx=4, pady=2)

        self._toggle_ga_params()

        # 2. Custom inputs: K1, K2, Cj
        input_box = ttk.LabelFrame(parent, text="2. Dữ liệu riêng (Người dùng nhập)", padding=10)
        input_box.pack(fill=tk.BOTH, expand=True, pady=(0, 8))

        k_frame = ttk.Frame(input_box)
        k_frame.pack(fill=tk.X, pady=(0, 6))

        self.k1_var = tk.StringVar(value="2")
        self.k2_var = tk.StringVar(value="3")

        ttk.Label(k_frame, text="K1 (Min phản biện/bài):").grid(row=0, column=0, sticky=tk.W, pady=2)
        ttk.Entry(k_frame, textvariable=self.k1_var, width=10).grid(row=0, column=1, padx=6, pady=2)

        ttk.Label(k_frame, text="K2 (Max phản biện/bài):").grid(row=1, column=0, sticky=tk.W, pady=2)
        ttk.Entry(k_frame, textvariable=self.k2_var, width=10).grid(row=1, column=1, padx=6, pady=2)

        ttk.Separator(input_box, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=6)

        ttk.Label(input_box, text="Năng lực C_j từng chuyên gia:", font=("Segoe UI", 9, "bold")).pack(anchor=tk.W)

        c_bar = ttk.Frame(input_box)
        c_bar.pack(fill=tk.X, pady=(2, 6))
        self.c_all_var = tk.StringVar(value="18")
        ttk.Label(c_bar, text="C chung =").pack(side=tk.LEFT)
        ttk.Entry(c_bar, textvariable=self.c_all_var, width=5).pack(side=tk.LEFT, padx=3)
        ttk.Button(c_bar, text="Áp dụng tất cả", command=self._apply_uniform_capacity).pack(side=tk.LEFT, padx=2)
        ttk.Button(c_bar, text="Mặc định CSDL", command=self._reset_db_capacities).pack(side=tk.LEFT, padx=2)

        ttk.Label(
            input_box,
            text="Chỉnh trực tiếp (định dạng Mã: Giá_trị):",
            foreground="#555555",
        ).pack(anchor=tk.W)

        self.cj_text = ScrolledText(input_box, height=11, font=("Consolas", 9))
        self.cj_text.pack(fill=tk.BOTH, expand=True, pady=(4, 0))

        # 3. Action buttons
        btn_frame = ttk.Frame(parent)
        btn_frame.pack(fill=tk.X)

        self.run_btn = ttk.Button(btn_frame, text="CHẠY PHÂN CÔNG (F5)", command=self._on_run_clicked)
        self.run_btn.pack(fill=tk.X, ipady=6, pady=(0, 6))

        sub_btns = ttk.Frame(btn_frame)
        sub_btns.pack(fill=tk.X)
        ttk.Button(sub_btns, text="Tạo lại CSDL 500 mẫu", command=self._on_regenerate_db).pack(
            side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 3)
        )
        ttk.Button(sub_btns, text="Xuất kết quả CSV", command=self._on_export_csv).pack(
            side=tk.LEFT, fill=tk.X, expand=True, padx=(3, 0)
        )

    def _build_right_panel(self, parent):
        summary_box = ttk.LabelFrame(parent, text="Tổng quan kết quả", padding=10)
        summary_box.pack(fill=tk.X, pady=(0, 8))

        self.sum_method = tk.StringVar(value="Phương pháp: -")
        self.sum_score = tk.StringVar(value="Tổng độ phù hợp (Z*): -")
        self.sum_std = tk.StringVar(value="Độ lệch chuẩn tải (σ): -")
        self.sum_time = tk.StringVar(value="Thời gian chạy: -")
        self.sum_msg = tk.StringVar(value="Trạng thái: Chưa chạy")

        ttk.Label(summary_box, textvariable=self.sum_method, font=("Segoe UI", 9, "bold")).grid(
            row=0, column=0, sticky=tk.W, padx=(0, 18), pady=2
        )
        ttk.Label(summary_box, textvariable=self.sum_score, font=("Segoe UI", 9, "bold"), foreground="#0b6623").grid(
            row=0, column=1, sticky=tk.W, padx=(0, 18), pady=2
        )
        ttk.Label(summary_box, textvariable=self.sum_std).grid(row=0, column=2, sticky=tk.W, padx=(0, 18), pady=2)
        ttk.Label(summary_box, textvariable=self.sum_time).grid(row=0, column=3, sticky=tk.W, pady=2)
        ttk.Label(summary_box, textvariable=self.sum_msg, foreground="#1f4e79").grid(
            row=1, column=0, columnspan=4, sticky=tk.W, pady=(4, 0)
        )

        self.notebook = ttk.Notebook(parent)
        self.notebook.pack(fill=tk.BOTH, expand=True)

        # Tab 1: Paper assignments
        tab_papers = ttk.Frame(self.notebook, padding=6)
        self.notebook.add(tab_papers, text="Phân công theo bài báo")

        search_bar = ttk.Frame(tab_papers)
        search_bar.pack(fill=tk.X, pady=(0, 6))
        ttk.Label(search_bar, text="Tìm kiếm (Mã bài / Tên & Chủ đề / Mã chuyên gia):").pack(side=tk.LEFT)
        self.search_var = tk.StringVar()
        self.search_var.trace_add("write", lambda *_: self._filter_paper_table())
        ttk.Entry(search_bar, textvariable=self.search_var, width=32).pack(side=tk.LEFT, padx=8)

        cols_p = ("code", "title", "topic", "reviewers", "scores", "total")
        self.paper_tree = ttk.Treeview(tab_papers, columns=cols_p, show="headings")
        self.paper_tree.heading("code", text="Mã bài")
        self.paper_tree.heading("title", text="Tên bài báo")
        self.paper_tree.heading("topic", text="Chủ đề T(p_i)")
        self.paper_tree.heading("reviewers", text="Chuyên gia được phân công")
        self.paper_tree.heading("scores", text="S_ij (Jaccard)")
        self.paper_tree.heading("total", text="Tổng điểm")

        self.paper_tree.column("code", width=65, anchor=tk.CENTER)
        self.paper_tree.column("title", width=220, anchor=tk.W)
        self.paper_tree.column("topic", width=180, anchor=tk.W)
        self.paper_tree.column("reviewers", width=150, anchor=tk.W)
        self.paper_tree.column("scores", width=140, anchor=tk.W)
        self.paper_tree.column("total", width=80, anchor=tk.CENTER)

        scroll_p = ttk.Scrollbar(tab_papers, orient=tk.VERTICAL, command=self.paper_tree.yview)
        self.paper_tree.configure(yscrollcommand=scroll_p.set)
        self.paper_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scroll_p.pack(side=tk.RIGHT, fill=tk.Y)

        # Tab 2: Reviewer loads
        tab_rev = ttk.Frame(self.notebook, padding=6)
        self.notebook.add(tab_rev, text="Thống kê tải chuyên gia")

        cols_r = ("code", "name", "expertise", "assigned", "capacity", "usage")
        self.rev_tree = ttk.Treeview(tab_rev, columns=cols_r, show="headings")
        self.rev_tree.heading("code", text="Mã CG")
        self.rev_tree.heading("name", text="Tên chuyên gia")
        self.rev_tree.heading("expertise", text="Lĩnh vực T(r_j)")
        self.rev_tree.heading("assigned", text="Số bài giao")
        self.rev_tree.heading("capacity", text="Năng lực C_j")
        self.rev_tree.heading("usage", text="Tỷ lệ tải (%)")

        self.rev_tree.column("code", width=65, anchor=tk.CENTER)
        self.rev_tree.column("name", width=165, anchor=tk.W)
        self.rev_tree.column("expertise", width=230, anchor=tk.W)
        self.rev_tree.column("assigned", width=95, anchor=tk.CENTER)
        self.rev_tree.column("capacity", width=95, anchor=tk.CENTER)
        self.rev_tree.column("usage", width=95, anchor=tk.CENTER)

        scroll_r = ttk.Scrollbar(tab_rev, orient=tk.VERTICAL, command=self.rev_tree.yview)
        self.rev_tree.configure(yscrollcommand=scroll_r.set)
        self.rev_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scroll_r.pack(side=tk.RIGHT, fill=tk.Y)

        # Tab 3: Visualization
        tab_viz = ttk.Frame(self.notebook, padding=6)
        self.notebook.add(tab_viz, text="Trực quan phân công")
        self._build_viz_tab(tab_viz)

        # Tab 4: DB Viewer
        tab_db = ttk.Frame(self.notebook, padding=6)
        self.notebook.add(tab_db, text="Xem CSDL")
        self._build_db_viewer_tab(tab_db)

    def _build_viz_tab(self, parent):
        ctrl = ttk.Frame(parent)
        ctrl.pack(fill=tk.X, pady=(0, 6))

        self.viz_mode_var = tk.StringVar(value="bipartite")
        ttk.Radiobutton(
            ctrl,
            text="Đồ thị hai phía (P -> R)",
            variable=self.viz_mode_var,
            value="bipartite",
            command=self._draw_visualization,
        ).pack(side=tk.LEFT, padx=(0, 10))
        ttk.Radiobutton(
            ctrl,
            text="Biểu đồ tải chuyên gia (L_j vs C_j)",
            variable=self.viz_mode_var,
            value="load_chart",
            command=self._draw_visualization,
        ).pack(side=tk.LEFT, padx=(0, 15))

        self.show_coi_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(
            ctrl,
            text="Hiện đường COI=1 (nét đứt đỏ)",
            variable=self.show_coi_var,
            command=self._draw_visualization,
        ).pack(side=tk.LEFT, padx=(0, 15))

        ttk.Button(ctrl, text="◀ Trước", command=lambda: self._change_viz_page(-1)).pack(side=tk.LEFT, padx=2)
        self.viz_page_label = ttk.Label(ctrl, text="Trang 1/50 (P001–P010)")
        self.viz_page_label.pack(side=tk.LEFT, padx=6)
        ttk.Button(ctrl, text="Sau ▶", command=lambda: self._change_viz_page(1)).pack(side=tk.LEFT, padx=2)

        self.viz_canvas = tk.Canvas(parent, bg="white", highlightthickness=1, highlightbackground="#cccccc")
        self.viz_canvas.pack(fill=tk.BOTH, expand=True)
        self.viz_canvas.bind("<Configure>", lambda _e: self._draw_visualization())

    def _build_db_viewer_tab(self, parent):
        top = ttk.Frame(parent)
        top.pack(fill=tk.X, pady=(0, 6))

        ttk.Label(top, text="Chọn bảng:").pack(side=tk.LEFT)
        self.db_table_var = tk.StringVar(value="papers")
        table_cb = ttk.Combobox(
            top,
            textvariable=self.db_table_var,
            values=["papers", "reviewers", "paper_reviewer_scores", "run_history", "assignments"],
            state="readonly",
            width=24,
        )
        table_cb.pack(side=tk.LEFT, padx=6)
        table_cb.bind("<<ComboboxSelected>>", lambda _e: self._on_db_table_change())

        ttk.Label(top, text="Lọc:").pack(side=tk.LEFT, padx=(8, 4))
        self.db_search_var = tk.StringVar()
        ttk.Entry(top, textvariable=self.db_search_var, width=22).pack(side=tk.LEFT)
        ttk.Button(top, text="Tìm", command=self._on_db_table_change).pack(side=tk.LEFT, padx=4)
        ttk.Button(top, text="Làm mới", command=self._refresh_db_viewer).pack(side=tk.LEFT, padx=2)

        ttk.Button(top, text="◀", width=3, command=lambda: self._change_db_page(-1)).pack(side=tk.RIGHT)
        self.db_page_label = ttk.Label(top, text="0 dòng")
        self.db_page_label.pack(side=tk.RIGHT, padx=6)
        ttk.Button(top, text="▶", width=3, command=lambda: self._change_db_page(1)).pack(side=tk.RIGHT)

        tree_frame = ttk.Frame(parent)
        tree_frame.pack(fill=tk.BOTH, expand=True)

        self.db_tree = ttk.Treeview(tree_frame, show="headings")
        scroll_y = ttk.Scrollbar(tree_frame, orient=tk.VERTICAL, command=self.db_tree.yview)
        scroll_x = ttk.Scrollbar(tree_frame, orient=tk.HORIZONTAL, command=self.db_tree.xview)
        self.db_tree.configure(yscrollcommand=scroll_y.set, xscrollcommand=scroll_x.set)

        self.db_tree.grid(row=0, column=0, sticky="nsew")
        scroll_y.grid(row=0, column=1, sticky="ns")
        scroll_x.grid(row=1, column=0, sticky="ew")
        tree_frame.rowconfigure(0, weight=1)
        tree_frame.columnconfigure(0, weight=1)

    def _toggle_ga_params(self):
        state = tk.NORMAL if self.method_var.get() == "GA" else tk.DISABLED
        for widget in (self.pop_entry, self.gen_entry, self.lambda_entry):
            widget.configure(state=state)

    def _load_db_into_ui(self):
        self.db_data = load_valid_data_from_db(DB_PATH)
        n = len(self.db_data["papers"])
        m = len(self.db_data["reviewers"])
        valid_cnt = len(self.db_data["valid_pairs"])
        coi_cnt = self.db_data["coi_count"]
        self.db_status_var.set(
            f"CSDL: {n} bài báo | {m} chuyên gia | COI=1 đã lọc: {coi_cnt:,} | Hợp lệ: {valid_cnt:,}"
        )
        self._reset_db_capacities()

    def _reset_db_capacities(self):
        lines = [f"{r[1]}: {r[4]}" for r in self.db_data["reviewers"]]
        self.cj_text.delete("1.0", tk.END)
        self.cj_text.insert("1.0", "\n".join(lines))

    def _apply_uniform_capacity(self):
        try:
            val = int(self.c_all_var.get().strip())
            if val < 0:
                raise ValueError
        except ValueError:
            messagebox.showerror("Lỗi nhập liệu", "Giá trị C chung phải là số nguyên không âm.")
            return
        lines = [f"{r[1]}: {val}" for r in self.db_data["reviewers"]]
        self.cj_text.delete("1.0", tk.END)
        self.cj_text.insert("1.0", "\n".join(lines))

    def _parse_user_inputs(self):
        k1 = int(self.k1_var.get().strip())
        k2 = int(self.k2_var.get().strip())
        if k1 < 1 or k2 < k1:
            raise ValueError("Yêu cầu 1 <= K1 <= K2.")

        raw_text = self.cj_text.get("1.0", tk.END).strip()
        reviewers = self.db_data["reviewers"]
        code_to_idx = {r[1]: idx for idx, r in enumerate(reviewers)}
        capacities = [r[4] for r in reviewers]

        tokens = [t.strip() for t in raw_text.replace(",", "\n").splitlines() if t.strip()]
        if len(tokens) == len(reviewers) and all(":" not in t for t in tokens):
            capacities = [int(t) for t in tokens]
        else:
            for line in tokens:
                if ":" in line:
                    code, val_str = line.split(":", 1)
                    code = code.strip().upper()
                    if code in code_to_idx:
                        capacities[code_to_idx[code]] = int(val_str.strip())
                else:
                    raise ValueError(f"Định dạng C_j không hợp lệ ở dòng: '{line}' (dùng 'R001: 18').")

        if any(c < 0 for c in capacities):
            raise ValueError("Năng lực C_j không được âm.")

        ga_params = None
        if self.method_var.get() == "GA":
            pop = int(self.pop_var.get().strip())
            gen = int(self.gen_var.get().strip())
            lam = float(self.lambda_var.get().strip())
            if pop < 10 or gen < 1 or lam < 0:
                raise ValueError("Tham số GA không hợp lệ (Quần thể >= 10, Thế hệ >= 1, λ >= 0).")
            ga_params = {"pop_size": pop, "generations": gen, "load_balance_weight": lam}

        return k1, k2, capacities, ga_params

    def _on_run_clicked(self):
        try:
            k1, k2, capacities, ga_params = self._parse_user_inputs()
        except ValueError as e:
            messagebox.showerror("Lỗi dữ liệu đầu vào", str(e))
            return

        method = self.method_var.get()
        self.run_btn.configure(state=tk.DISABLED)
        self.sum_msg.set("Trạng thái: Đang chạy thuật toán, vui lòng đợi...")

        def worker():
            if method == "ILP":
                res = solve_ilp_lp(
                    self.db_data["papers"],
                    self.db_data["reviewers"],
                    self.db_data["valid_pairs"],
                    k1,
                    k2,
                    capacities,
                )
            else:
                res = solve_ga_local_search(
                    self.db_data["papers"],
                    self.db_data["reviewers"],
                    self.db_data["valid_pairs"],
                    k1,
                    k2,
                    capacities,
                    **ga_params,
                )

            if res.get("assignments"):
                save_run_result(
                    res["method"],
                    k1,
                    k2,
                    res["total_score"],
                    res["load_std"],
                    res["runtime_sec"],
                    res["assignments"],
                    DB_PATH,
                )

            self.after(0, lambda: self._display_result(res, capacities))

        threading.Thread(target=worker, daemon=True).start()

    def _display_result(self, res, capacities):
        self.run_btn.configure(state=tk.NORMAL)
        self.last_result = res
        self.last_capacities = capacities

        if not res.get("feasible") and "assignments" not in res:
            self.sum_method.set(f"Phương pháp: {self.method_var.get()}")
            self.sum_score.set("Tổng độ phù hợp (Z*): Vô nghiệm")
            self.sum_std.set("Độ lệch chuẩn tải (σ): -")
            self.sum_time.set(f"Thời gian chạy: {res['runtime_sec']:.4f} s")
            self.sum_msg.set(f"Trạng thái: {res['message']}")
            messagebox.showwarning("Không khả thi", res["message"])
            return

        self.sum_method.set(f"Phương pháp: {res['method']}")
        self.sum_score.set(f"Tổng độ phù hợp (Z*): {res['total_score']:.2f}")
        self.sum_std.set(f"Độ lệch chuẩn tải (σ): {res['load_std']:.4f}")
        self.sum_time.set(f"Thời gian chạy: {res['runtime_sec']:.4f} s")
        self.sum_msg.set(f"Trạng thái: {res['message']} (Đã lưu vào CSDL)")

        rev_map = {r[0]: r[1] for r in self.db_data["reviewers"]}
        by_paper = {}
        for p_id, r_id, sim in res["assignments"]:
            by_paper.setdefault(p_id, []).append((rev_map[r_id], sim))

        self.paper_rows_cache = []
        for p_id, code, title, topic in self.db_data["papers"]:
            items = sorted(by_paper.get(p_id, []), key=lambda x: x[0])
            rev_str = ", ".join(x[0] for x in items)
            score_str = ", ".join(f"{x[1]:.2f}" for x in items)
            total_p = sum(x[1] for x in items)
            self.paper_rows_cache.append((code, title, topic, rev_str, score_str, f"{total_p:.2f}"))

        self._filter_paper_table()

        self.rev_tree.delete(*self.rev_tree.get_children())
        loads = res["loads"]
        for idx, (_r_id, code, name, expertise, _def_cap) in enumerate(self.db_data["reviewers"]):
            cap = capacities[idx]
            assigned = int(loads[idx])
            pct = f"{(assigned / cap * 100):.1f}%" if cap > 0 else "N/A"
            self.rev_tree.insert("", tk.END, values=(code, name, expertise, assigned, cap, pct))

        self._draw_visualization()
        self._refresh_db_viewer()

    def _filter_paper_table(self):
        query = self.search_var.get().strip().lower()
        self.paper_tree.delete(*self.paper_tree.get_children())
        for row in self.paper_rows_cache:
            if not query or any(query in str(cell).lower() for cell in row[:4]):
                self.paper_tree.insert("", tk.END, values=row)

    def _change_viz_page(self, delta: int):
        if not self.db_data:
            return
        max_page = max(0, (len(self.db_data["papers"]) - 1) // self.viz_page_size)
        self.viz_page = max(0, min(max_page, self.viz_page + delta))
        self._draw_visualization()

    def _draw_visualization(self):
        canvas = self.viz_canvas
        canvas.delete("all")
        w = canvas.winfo_width()
        h = canvas.winfo_height()
        if w < 100 or h < 100:
            return

        if not self.last_result or "assignments" not in self.last_result:
            canvas.create_text(
                w // 2,
                h // 2,
                text="Hãy nhấn 'CHẠY PHÂN CÔNG (F5)' để trực quan hóa kết quả.",
                font=("Segoe UI", 11),
                fill="#666666",
            )
            return

        if self.viz_mode_var.get() == "load_chart":
            self._draw_load_chart(canvas, w, h)
        else:
            self._draw_bipartite_graph(canvas, w, h)

    def _draw_bipartite_graph(self, canvas: tk.Canvas, w: int, h: int):
        papers = self.db_data["papers"]
        reviewers = self.db_data["reviewers"]
        rev_by_id = {r[0]: (idx, r) for idx, r in enumerate(reviewers)}
        loads = self.last_result["loads"]

        start = self.viz_page * self.viz_page_size
        end = min(len(papers), start + self.viz_page_size)
        total_pages = (len(papers) - 1) // self.viz_page_size + 1
        self.viz_page_label.config(
            text=f"Trang {self.viz_page + 1}/{total_pages} ({papers[start][1]}–{papers[end - 1][1]})"
        )

        sub_papers = papers[start:end]
        sub_pids = {p[0] for p in sub_papers}

        # Assignments for these papers
        assigned_edges = []
        involved_rids = set()
        for p_id, r_id, sim in self.last_result["assignments"]:
            if p_id in sub_pids:
                assigned_edges.append((p_id, r_id, sim))
                involved_rids.add(r_id)

        coi_pairs = set()
        if self.show_coi_var.get():
            coi_pairs = load_coi_pairs_for_papers(list(sub_pids), DB_PATH)
            for _p_id, r_id in coi_pairs:
                if len(involved_rids) < 22:
                    involved_rids.add(r_id)

        sub_reviewers = sorted([rev_by_id[rid][1] for rid in involved_rids], key=lambda r: r[0])

        # Legend
        canvas.create_text(20, 18, anchor=tk.W, text="ĐỒ THỊ PHÂN CÔNG HAI PHÍA (P → R)", font=("Segoe UI", 10, "bold"), fill="#1f4e79")
        canvas.create_line(w - 360, 18, w - 320, 18, fill="#1b7f37", width=2.5)
        canvas.create_text(w - 315, 18, anchor=tk.W, text="Phân công (x_ij=1)", font=("Segoe UI", 8))
        canvas.create_line(w - 200, 18, w - 160, 18, fill="#d93025", width=1.2, dash=(4, 3))
        canvas.create_text(w - 155, 18, anchor=tk.W, text="Xung đột COI=1", font=("Segoe UI", 8))

        left_x = 220
        right_x = w - 250
        top_y = 48
        usable_h = max(200, h - 70)

        p_coords = {}
        p_step = usable_h / max(1, len(sub_papers))
        for idx, p in enumerate(sub_papers):
            y = top_y + (idx + 0.5) * p_step
            p_coords[p[0]] = (left_x, y)
            short_topic = p[3][:32] + ("..." if len(p[3]) > 32 else "")
            canvas.create_text(left_x - 14, y, anchor=tk.E, text=f"{p[1]} [{short_topic}]", font=("Segoe UI", 8), fill="#222222")
            canvas.create_oval(left_x - 7, y - 7, left_x + 7, y + 7, fill="#4a90d9", outline="#1f4e79")

        r_coords = {}
        r_step = usable_h / max(1, len(sub_reviewers))
        for idx, r in enumerate(sub_reviewers):
            r_idx = rev_by_id[r[0]][0]
            y = top_y + (idx + 0.5) * r_step
            r_coords[r[0]] = (right_x, y)
            cap = self.last_capacities[r_idx] if self.last_capacities else r[4]
            short_exp = r[3][:28] + ("..." if len(r[3]) > 28 else "")
            canvas.create_text(
                right_x + 14,
                y,
                anchor=tk.W,
                text=f"{r[1]} ({loads[r_idx]}/{cap}) [{short_exp}]",
                font=("Segoe UI", 8),
                fill="#222222",
            )
            canvas.create_oval(right_x - 7, y - 7, right_x + 7, y + 7, fill="#f4b400", outline="#b06000")

        # Draw COI dashed red lines first
        if self.show_coi_var.get():
            for p_id, r_id in coi_pairs:
                if p_id in p_coords and r_id in r_coords:
                    x1, y1 = p_coords[p_id]
                    x2, y2 = r_coords[r_id]
                    canvas.create_line(x1 + 7, y1, x2 - 7, y2, fill="#e67c73", width=1, dash=(4, 3))

        # Draw assigned solid green lines with Jaccard S_ij label
        for p_id, r_id, sim in assigned_edges:
            if p_id in p_coords and r_id in r_coords:
                x1, y1 = p_coords[p_id]
                x2, y2 = r_coords[r_id]
                canvas.create_line(x1 + 7, y1, x2 - 7, y2, fill="#1b7f37", width=2.2)
                mx = (x1 + x2) * 0.5 + ((hash((p_id, r_id)) % 5) - 2) * 14
                my = (y1 + y2) * 0.5
                canvas.create_rectangle(mx - 16, my - 7, mx + 16, my + 7, fill="#e6f4ea", outline="")
                canvas.create_text(mx, my, text=f"{sim:.2f}", font=("Segoe UI", 7, "bold"), fill="#137333")

    def _draw_load_chart(self, canvas: tk.Canvas, w: int, h: int):
        loads = self.last_result["loads"]
        caps = self.last_capacities or [r[4] for r in self.db_data["reviewers"]]
        m = len(loads)
        max_val = max(max(loads), max(caps), 1)

        self.viz_page_label.config(text=f"Toàn bộ {m} chuyên gia (σ = {self.last_result['load_std']:.4f})")
        canvas.create_text(
            20,
            18,
            anchor=tk.W,
            text=f"PHÂN BỐ TẢI CHUYÊN GIA ({self.last_result['method']})",
            font=("Segoe UI", 10, "bold"),
            fill="#1f4e79",
        )
        canvas.create_rectangle(w - 280, 12, w - 266, 24, fill="#4285f4", outline="")
        canvas.create_text(w - 260, 18, anchor=tk.W, text="Số bài được giao (L_j)", font=("Segoe UI", 8))
        canvas.create_line(w - 130, 18, w - 105, 18, fill="#d93025", width=2)
        canvas.create_text(w - 100, 18, anchor=tk.W, text="Giới hạn C_j", font=("Segoe UI", 8))

        pad_l, pad_r, pad_t, pad_b = 50, 20, 48, 40
        plot_w = max(200, w - pad_l - pad_r)
        plot_h = max(120, h - pad_t - pad_b)

        # Axes & grid
        canvas.create_line(pad_l, pad_t, pad_l, pad_t + plot_h, fill="#444444")
        canvas.create_line(pad_l, pad_t + plot_h, pad_l + plot_w, pad_t + plot_h, fill="#444444")
        for tick in range(0, max_val + 1, max(1, max_val // 5)):
            y = pad_t + plot_h - (tick / max_val) * plot_h
            canvas.create_line(pad_l, y, pad_l + plot_w, y, fill="#eeeeee")
            canvas.create_text(pad_l - 8, y, anchor=tk.E, text=str(tick), font=("Segoe UI", 8))

        bar_w = plot_w / m
        for j in range(m):
            x0 = pad_l + j * bar_w + 1
            x1 = pad_l + (j + 1) * bar_w - 1
            y_val = pad_t + plot_h - (loads[j] / max_val) * plot_h
            color = "#d93025" if loads[j] > caps[j] else "#4285f4"
            canvas.create_rectangle(x0, y_val, max(x0 + 1, x1), pad_t + plot_h, fill=color, outline="")

            y_cap = pad_t + plot_h - (caps[j] / max_val) * plot_h
            canvas.create_line(x0, y_cap, max(x0 + 1, x1), y_cap, fill="#d93025", width=2)

            if j % 10 == 0:
                canvas.create_text((x0 + x1) / 2, pad_t + plot_h + 12, text=f"R{j + 1:03d}", font=("Segoe UI", 7))

    def _on_db_table_change(self):
        self.db_page = 0
        self._refresh_db_viewer()

    def _change_db_page(self, delta: int):
        self.db_page = max(0, self.db_page + delta)
        self._refresh_db_viewer()

    def _refresh_db_viewer(self):
        table = self.db_table_var.get()
        search = self.db_search_var.get()
        offset = self.db_page * self.db_page_size
        cols, rows, total = query_table_preview(table, search, self.db_page_size, offset, DB_PATH)

        max_page = max(0, (total - 1) // self.db_page_size)
        if self.db_page > max_page:
            self.db_page = max_page
            offset = self.db_page * self.db_page_size
            cols, rows, total = query_table_preview(table, search, self.db_page_size, offset, DB_PATH)

        self.db_page_label.config(text=f"Trang {self.db_page + 1}/{max_page + 1} (Tổng {total:,} dòng)")
        self.db_tree.delete(*self.db_tree.get_children())
        self.db_tree["columns"] = cols
        for c in cols:
            self.db_tree.heading(c, text=c)
            self.db_tree.column(c, width=140, anchor=tk.W)
        for row in rows:
            self.db_tree.insert("", tk.END, values=row)

    def _on_regenerate_db(self):
        if not messagebox.askyesno(
            "Xác nhận",
            "Tạo lại CSDL ngẫu nhiên 500 bài báo (nhiều chủ đề), 100 chuyên gia (nhiều lĩnh vực), Jaccard S_ij và COI mới?",
        ):
            return
        generate_dataset(DB_PATH, seed=None)
        self._load_db_into_ui()
        self._refresh_db_viewer()
        messagebox.showinfo("Hoàn tất", "Đã tạo lại CSDL 500 mẫu thành công!")

    def _on_export_csv(self):
        if not self.paper_rows_cache:
            messagebox.showinfo("Thông báo", "Chưa có kết quả để xuất.")
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".csv",
            filetypes=[("CSV files", "*.csv")],
            initialfile="ket_qua_phan_cong.csv",
        )
        if not path:
            return
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow(["Ma bai", "Ten bai bao", "Chu de", "Chuyen gia duoc phan cong", "S_ij (Jaccard)", "Tong diem"])
            writer.writerows(self.paper_rows_cache)
        messagebox.showinfo("Thành công", f"Đã xuất kết quả ra {path}")


if __name__ == "__main__":
    app = ReviewerAssignmentApp()
    app.mainloop()
