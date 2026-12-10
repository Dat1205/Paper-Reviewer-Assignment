import csv
import threading
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
from tkinter.scrolledtext import ScrolledText

from db_setup import (
    DB_PATH,
    build_database_from_huggingface,
    get_conferences,
    load_valid_data_from_db,
    load_coi_pairs_for_papers,
    query_table_preview,
    save_run_result,
)
from solvers import solve_ilp_lp, solve_ga_local_search, compare_with_actual


TOKENS = {
    "bg": "#f5f7fa",
    "surface": "#ffffff",
    "surface_alt": "#f8fafc",
    "border": "#d0d7de",
    "text": "#1f2328",
    "muted": "#57606a",
    "primary": "#1f4e79",
    "primary_hover": "#163a5a",
    "primary_fg": "#ffffff",
    "success": "#0b6623",
    "success_bg": "#eafaf1",
    "warning": "#9a6700",
    "warning_bg": "#fff8c5",
    "danger": "#cf222e",
    "danger_bg": "#ffebe9",
    "tooltip_bg": "#fffde7",
    "font_family": "Segoe UI",
    "font_mono": "Consolas",
}


class ReviewerAssignmentApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Hệ Trợ Giúp Quyết Định - Phân Công Phản Biện (Dữ Liệu Thực Tế Hugging Face)")
        self.geometry("1320x840")
        self.minsize(1024, 680)
        self.configure(bg=TOKENS["bg"])

        self.conferences = []
        self.current_conf_id = 1
        self.db_data = None
        self.last_result = None
        self.last_comparison = None
        self.last_capacities = None
        self.paper_rows_cache = []
        self.compare_rows_cache = []
        self.is_busy = False

        self.viz_page = 0
        self.viz_page_size = 10
        self.db_page = 0
        self.db_page_size = 300

        self._setup_styles()
        self._build_menu()
        self._build_ui()
        self._load_conferences_and_data()
        self._refresh_db_viewer()

        self.bind("<F5>", lambda _e: self._on_run_clicked())
        self.bind("<Control-f>", self._focus_active_search)

    def _setup_styles(self):
        style = ttk.Style(self)
        if "clam" in style.theme_names():
            style.theme_use("clam")

        ff = TOKENS["font_family"]
        style.configure(".", background=TOKENS["bg"], foreground=TOKENS["text"], font=(ff, 9))
        style.configure("TFrame", background=TOKENS["bg"])
        style.configure("Card.TFrame", background=TOKENS["surface"], relief="flat")
        style.configure("TLabelframe", background=TOKENS["bg"], bordercolor=TOKENS["border"])
        style.configure("TLabelframe.Label", background=TOKENS["bg"], foreground=TOKENS["primary"], font=(ff, 9, "bold"))
        style.configure("TLabel", background=TOKENS["bg"], foreground=TOKENS["text"])
        style.configure("Muted.TLabel", background=TOKENS["bg"], foreground=TOKENS["muted"], font=(ff, 8))
        style.configure("Error.TLabel", background=TOKENS["danger_bg"], foreground=TOKENS["danger"], font=(ff, 8, "bold"), padding=(8, 4))
        style.configure("TCheckbutton", background=TOKENS["bg"])
        style.configure("TRadiobutton", background=TOKENS["bg"])

        style.configure("TButton", padding=(10, 5), font=(ff, 9))
        style.configure(
            "Primary.TButton",
            background=TOKENS["primary"],
            foreground=TOKENS["primary_fg"],
            font=(ff, 10, "bold"),
            padding=(12, 8),
        )
        style.map(
            "Primary.TButton",
            background=[("active", TOKENS["primary_hover"]), ("disabled", TOKENS["border"])],
            foreground=[("disabled", TOKENS["muted"])],
        )

        style.configure("TNotebook", background=TOKENS["bg"], tabmargins=[2, 4, 2, 0])
        style.configure("TNotebook.Tab", padding=(12, 6), font=(ff, 9, "bold"))
        style.map("TNotebook.Tab", background=[("selected", TOKENS["surface"])], foreground=[("selected", TOKENS["primary"])])

        style.configure("Treeview", background=TOKENS["surface"], fieldbackground=TOKENS["surface"], rowheight=26, font=(ff, 9))
        style.configure("Treeview.Heading", background=TOKENS["surface_alt"], foreground=TOKENS["primary"], font=(ff, 9, "bold"), padding=(6, 5))
        style.map("Treeview", background=[("selected", "#dbeafe")], foreground=[("selected", TOKENS["text"])])

    def _focus_active_search(self, _event=None):
        tab_idx = self.notebook.index(self.notebook.select())
        target = {0: getattr(self, "paper_search_entry", None), 3: getattr(self, "cmp_search_entry", None), 4: getattr(self, "db_search_entry", None)}.get(tab_idx)
        if target is not None:
            target.focus_set()
            target.selection_range(0, tk.END)
        return "break"

    def _build_menu(self):
        menubar = tk.Menu(self)

        menu_sys = tk.Menu(menubar, tearoff=0)
        menu_sys.add_command(label="Tải lại CSDL từ Hugging Face", command=self._on_regenerate_db)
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
        menu_view.add_command(label="Màn hình nhập liệu", command=self._show_input_screen)
        menu_view.add_separator()
        menu_view.add_command(label="Phân công theo bài báo", command=lambda: self._show_result_tab(0))
        menu_view.add_command(label="Thống kê tải chuyên gia", command=lambda: self._show_result_tab(1))
        menu_view.add_command(label="Trực quan phân công", command=lambda: self._show_result_tab(2))
        menu_view.add_command(label="Đối chiếu kết quả thực tế", command=lambda: self._show_result_tab(3))
        menu_view.add_command(label="Xem Cơ sở dữ liệu", command=lambda: self._show_result_tab(4))
        menubar.add_cascade(label="Màn hình", menu=menu_view)

        menu_help = tk.Menu(menubar, tearoff=0)
        menu_help.add_command(label="Thông tin mô hình & CSDL Hugging Face", command=self._show_about)
        menubar.add_cascade(label="Trợ giúp", menu=menu_help)

        self.config(menu=menubar)

    def _select_method(self, method_code: str):
        self.method_var.set(method_code)
        self._toggle_ga_params()

    def _show_about(self):
        messagebox.showinfo(
            "Thông tin mô hình",
            "Hệ Trợ Giúp Quyết Định Phân Công Phản Biện (Final)\n\n"
            "- Nguồn dữ liệu: Hugging Face (Reviewerly/RottenReviews)\n"
            "  + SWJ: SemanticWebJournal (tập ít bản ghi nhất)\n"
            "  + F1000: F1000Journal (tập nhiều bản ghi nhất)\n"
            "- CSDL SQLite chuẩn hóa theo ERD: CONFERENCES, PAPERS, REVIEWERS, SCORE, RUN_HISTORY, PHAN_CONG.\n"
            "- Độ phù hợp: TF-IDF Cosine Similarity giữa bài báo (title, topic, abstract) và expertise reviewer.\n"
            "- Ràng buộc COI: Tự động phát hiện trùng tên tác giả - người phản biện.\n"
            "- 2 chế độ giải: ILP/LP (HiGHS) và GA + Tối ưu cục bộ, kèm màn hình đối chiếu kết quả thực tế.",
        )

    def _build_ui(self):
        header = ttk.Frame(self, padding=(12, 8))
        header.pack(fill=tk.X)

        ttk.Label(
            header,
            text="HỆ TRỢ GIÚP QUYẾT ĐỊNH PHÂN CÔNG PHẢN BIỆN",
            font=(TOKENS["font_family"], 12, "bold"),
            foreground=TOKENS["primary"],
        ).pack(side=tk.LEFT)

        self.db_status_var = tk.StringVar(value="Đang tải CSDL...")
        ttk.Label(header, textvariable=self.db_status_var, foreground=TOKENS["primary"]).pack(side=tk.RIGHT)

        self.stage_frame = ttk.Frame(self, padding=(10, 0, 10, 10))
        self.stage_frame.pack(fill=tk.BOTH, expand=True)

        self.input_screen = ttk.Frame(self.stage_frame)
        self.result_screen = ttk.Frame(self.stage_frame)

        self._build_left_panel(self.input_screen)
        self._build_right_panel(self.result_screen)

        self.active_screen = "input"
        self.input_screen.pack(fill=tk.BOTH, expand=True)

    def _show_input_screen(self):
        self.result_screen.pack_forget()
        self.input_screen.pack(fill=tk.BOTH, expand=True)
        self.active_screen = "input"

    def _show_result_screen(self):
        self.input_screen.pack_forget()
        self.result_screen.pack(fill=tk.BOTH, expand=True)
        self.active_screen = "result"

    def _show_result_tab(self, tab_index: int):
        self._show_result_screen()
        self.notebook.select(tab_index)

    def _build_left_panel(self, parent):
        # 2-column spacious layout for the dedicated input screen
        cols_wrap = ttk.Frame(parent, padding=(4, 4))
        cols_wrap.pack(fill=tk.BOTH, expand=True)
        cols_wrap.columnconfigure(0, weight=1, uniform="input_col")
        cols_wrap.columnconfigure(1, weight=1, uniform="input_col")
        cols_wrap.rowconfigure(0, weight=1)

        left_col = ttk.Frame(cols_wrap, padding=(0, 0, 8, 0))
        left_col.grid(row=0, column=0, sticky="nsew")
        right_col = ttk.Frame(cols_wrap, padding=(8, 0, 0, 0))
        right_col.grid(row=0, column=1, sticky="nsew")

        # 0. Conference selection
        conf_box = ttk.LabelFrame(left_col, text="0. Chọn hội thảo / tạp chí", padding=12)
        conf_box.pack(fill=tk.X, pady=(0, 10))

        self.conf_var = tk.StringVar()
        self.conf_cb = ttk.Combobox(conf_box, textvariable=self.conf_var, state="readonly")
        self.conf_cb.pack(fill=tk.X)
        self.conf_cb.bind("<<ComboboxSelected>>", self._on_conference_changed)

        # 1. Method selection
        method_box = ttk.LabelFrame(left_col, text="1. Chọn phương pháp giải", padding=12)
        method_box.pack(fill=tk.X, pady=(0, 10))

        self.method_var = tk.StringVar(value="ILP")
        ttk.Radiobutton(
            method_box,
            text="ILP/LP (Quy hoạch tuyến tính nguyên - HiGHS)",
            variable=self.method_var,
            value="ILP",
            command=self._toggle_ga_params,
        ).pack(anchor=tk.W, pady=3)
        ttk.Radiobutton(
            method_box,
            text="GA + Tối ưu cục bộ (Giải thuật di truyền)",
            variable=self.method_var,
            value="GA",
            command=self._toggle_ga_params,
        ).pack(anchor=tk.W, pady=3)

        self.ga_frame = ttk.Frame(method_box, padding=(18, 8, 0, 0))
        self.ga_frame.pack(fill=tk.X)

        self.pop_var = tk.StringVar(value="25")
        self.gen_var = tk.StringVar(value="40")
        self.lambda_var = tk.StringVar(value="0.05")

        ttk.Label(self.ga_frame, text="Quần thể:").grid(row=0, column=0, sticky=tk.W, pady=3)
        self.pop_entry = ttk.Entry(self.ga_frame, textvariable=self.pop_var, width=9)
        self.pop_entry.grid(row=0, column=1, padx=6, pady=3)

        ttk.Label(self.ga_frame, text="Thế hệ:").grid(row=0, column=2, sticky=tk.W, padx=(10, 0), pady=3)
        self.gen_entry = ttk.Entry(self.ga_frame, textvariable=self.gen_var, width=9)
        self.gen_entry.grid(row=0, column=3, padx=6, pady=3)

        ttk.Label(self.ga_frame, text="Cân bằng tải (λ):").grid(row=1, column=0, columnspan=2, sticky=tk.W, pady=3)
        self.lambda_entry = ttk.Entry(self.ga_frame, textvariable=self.lambda_var, width=9)
        self.lambda_entry.grid(row=1, column=2, padx=6, pady=3)

        self._toggle_ga_params()

        # 2a. K1, K2 in left_col so everything fits cleanly
        k_box = ttk.LabelFrame(left_col, text="2. Định mức phản biện mỗi bài báo", padding=12)
        k_box.pack(fill=tk.X, pady=(0, 10))

        self.k1_var = tk.StringVar(value="2")
        self.k2_var = tk.StringVar(value="3")

        ttk.Label(k_box, text="K1 (Min phản biện/bài):").grid(row=0, column=0, sticky=tk.W, pady=3)
        self.k1_entry = ttk.Entry(k_box, textvariable=self.k1_var, width=12)
        self.k1_entry.grid(row=0, column=1, padx=8, pady=3, sticky=tk.W)

        ttk.Label(k_box, text="K2 (Max phản biện/bài):").grid(row=1, column=0, sticky=tk.W, pady=3)
        self.k2_entry = ttk.Entry(k_box, textvariable=self.k2_var, width=12)
        self.k2_entry.grid(row=1, column=1, padx=8, pady=3, sticky=tk.W)

        # 2b. Cj in right_col
        input_box = ttk.LabelFrame(right_col, text="3. Năng lực C_j từng chuyên gia", padding=12)
        input_box.pack(fill=tk.BOTH, expand=True)

        c_bar = ttk.Frame(input_box)
        c_bar.pack(fill=tk.X, pady=(0, 8))
        self.c_all_var = tk.StringVar(value="8")
        ttk.Label(c_bar, text="C chung =").pack(side=tk.LEFT)
        self.c_all_entry = ttk.Entry(c_bar, textvariable=self.c_all_var, width=6)
        self.c_all_entry.pack(side=tk.LEFT, padx=4)
        ttk.Button(c_bar, text="Áp dụng tất cả", command=self._apply_uniform_capacity).pack(side=tk.LEFT, padx=3)
        ttk.Button(c_bar, text="Mặc định CSDL", command=self._reset_db_capacities).pack(side=tk.LEFT, padx=3)

        ttk.Label(
            input_box,
            text="Chỉnh trực tiếp (định dạng Mã: Giá_trị):",
            style="Muted.TLabel",
        ).pack(anchor=tk.W)

        self.cj_text = ScrolledText(input_box, height=12, font=(TOKENS["font_mono"], 9), relief=tk.SOLID, borderwidth=1)
        self.cj_text.pack(fill=tk.BOTH, expand=True, pady=(4, 0))

        # Bottom action bar on input screen
        self.input_error_var = tk.StringVar(value="")
        self.input_error_lbl = ttk.Label(
            parent, textvariable=self.input_error_var, style="Error.TLabel", wraplength=900
        )

        action_bar = ttk.Frame(parent, padding=(4, 8, 4, 0))
        action_bar.pack(fill=tk.X)

        status_row = ttk.Frame(action_bar)
        status_row.pack(fill=tk.X, pady=(0, 6))
        self.input_status_var = tk.StringVar(value="Sẵn sàng. Nhập tham số và nhấn 'CHẠY PHÂN CÔNG (F5)' để xem kết quả.")
        self.input_status_lbl = ttk.Label(status_row, textvariable=self.input_status_var, foreground=TOKENS["primary"])
        self.input_status_lbl.pack(side=tk.LEFT)
        self.input_progress = ttk.Progressbar(status_row, mode="indeterminate", length=200)
        self.input_progress.pack(side=tk.RIGHT)

        btn_row = ttk.Frame(action_bar)
        btn_row.pack(fill=tk.X)
        self.run_btn = ttk.Button(
            btn_row, text="CHẠY PHÂN CÔNG (F5)", style="Primary.TButton", command=self._on_run_clicked
        )
        self.run_btn.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 6))
        self.regen_btn = ttk.Button(btn_row, text="Tải lại dữ liệu HF", command=self._on_regenerate_db)
        self.regen_btn.pack(side=tk.LEFT, padx=(0, 6))
        ttk.Button(btn_row, text="Xem CSDL", command=lambda: self._show_result_tab(4)).pack(side=tk.LEFT)

    def _create_tree_container(self, parent, columns=None, empty_text="Chưa có dữ liệu.", action_text=None, action_cmd=None):
        """Create a Treeview with both scrollbars, row tags, and an empty-state overlay."""
        container = ttk.Frame(parent)
        container.pack(fill=tk.BOTH, expand=True)
        container.rowconfigure(0, weight=1)
        container.columnconfigure(0, weight=1)

        kwargs = {"show": "headings"}
        if columns is not None:
            kwargs["columns"] = columns
        tree = ttk.Treeview(container, **kwargs)
        scroll_y = ttk.Scrollbar(container, orient=tk.VERTICAL, command=tree.yview)
        scroll_x = ttk.Scrollbar(container, orient=tk.HORIZONTAL, command=tree.xview)
        tree.configure(yscrollcommand=scroll_y.set, xscrollcommand=scroll_x.set)

        tree.grid(row=0, column=0, sticky="nsew")
        scroll_y.grid(row=0, column=1, sticky="ns")
        scroll_x.grid(row=1, column=0, sticky="ew")

        tree.tag_configure("odd", background=TOKENS["surface"])
        tree.tag_configure("even", background=TOKENS["surface_alt"])
        tree.tag_configure("match", background=TOKENS["success_bg"])
        tree.tag_configure("mismatch", background=TOKENS["warning_bg"])
        tree.tag_configure("overload", background=TOKENS["danger_bg"])

        empty_frame = ttk.Frame(container, style="Card.TFrame", padding=20)
        empty_var = tk.StringVar(value=empty_text)
        ttk.Label(
            empty_frame,
            textvariable=empty_var,
            background=TOKENS["surface"],
            foreground=TOKENS["muted"],
            font=(TOKENS["font_family"], 10),
            justify=tk.CENTER,
            wraplength=420,
        ).pack(pady=(0, 8))
        action_btn = None
        if action_text and action_cmd:
            action_btn = ttk.Button(empty_frame, text=action_text, command=action_cmd)
            action_btn.pack()

        tree._empty_overlay = (empty_frame, empty_var, action_btn)
        return tree

    def _set_tree_empty_state(self, tree: ttk.Treeview, is_empty: bool, message: str | None = None, action_text: str | None = None, action_cmd=None):
        overlay = getattr(tree, "_empty_overlay", None)
        if not overlay:
            return
        empty_frame, empty_var, action_btn = overlay
        if is_empty:
            if message is not None:
                empty_var.set(message)
            if action_btn is not None:
                if action_text is not None:
                    action_btn.configure(text=action_text)
                if action_cmd is not None:
                    action_btn.configure(command=action_cmd)
                action_btn.pack()
            empty_frame.place(relx=0.5, rely=0.45, anchor=tk.CENTER)
            empty_frame.lift()
        else:
            empty_frame.place_forget()

    def _build_right_panel(self, parent):
        nav_bar = ttk.Frame(parent, padding=(0, 2, 0, 8))
        nav_bar.pack(fill=tk.X)

        self.back_btn = ttk.Button(nav_bar, text="◀ Quay lại màn hình nhập", command=self._show_input_screen)
        self.back_btn.pack(side=tk.LEFT)

        self.rerun_btn = ttk.Button(nav_bar, text="Chạy lại (F5)", style="Primary.TButton", command=self._on_run_clicked)
        self.rerun_btn.pack(side=tk.RIGHT, padx=(6, 0))
        self.export_btn = ttk.Button(nav_bar, text="Xuất kết quả CSV", command=self._on_export_csv)
        self.export_btn.pack(side=tk.RIGHT)

        summary_box = ttk.LabelFrame(parent, text="Tổng quan kết quả", padding=10)
        summary_box.pack(fill=tk.X, pady=(0, 8))

        self.sum_method = tk.StringVar(value="Phương pháp: -")
        self.sum_score = tk.StringVar(value="Tổng độ phù hợp (Z*): -")
        self.sum_std = tk.StringVar(value="Độ lệch chuẩn tải (σ): -")
        self.sum_time = tk.StringVar(value="Thời gian chạy: -")
        self.sum_msg = tk.StringVar(value="Trạng thái: Chưa chạy (Nhấn F5 hoặc nút CHẠY PHÂN CÔNG)")

        ff = TOKENS["font_family"]
        ttk.Label(summary_box, textvariable=self.sum_method, font=(ff, 9, "bold")).grid(
            row=0, column=0, sticky=tk.W, padx=(0, 18), pady=2
        )
        ttk.Label(summary_box, textvariable=self.sum_score, font=(ff, 9, "bold"), foreground=TOKENS["success"]).grid(
            row=0, column=1, sticky=tk.W, padx=(0, 18), pady=2
        )
        ttk.Label(summary_box, textvariable=self.sum_std).grid(row=0, column=2, sticky=tk.W, padx=(0, 18), pady=2)
        ttk.Label(summary_box, textvariable=self.sum_time).grid(row=0, column=3, sticky=tk.W, pady=2)

        self.sum_msg_lbl = ttk.Label(summary_box, textvariable=self.sum_msg, foreground=TOKENS["primary"])
        self.sum_msg_lbl.grid(row=1, column=0, columnspan=3, sticky=tk.W, pady=(4, 0))
        self.progress_bar = ttk.Progressbar(summary_box, mode="indeterminate", length=180)
        self.progress_bar.grid(row=1, column=3, sticky=tk.E, pady=(4, 0))
        summary_box.columnconfigure(3, weight=1)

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
        self.paper_search_entry = ttk.Entry(search_bar, textvariable=self.search_var, width=32)
        self.paper_search_entry.pack(side=tk.LEFT, padx=8)
        self.paper_search_entry.bind("<Escape>", lambda _e: self.search_var.set(""))
        ttk.Button(search_bar, text="Xóa lọc", command=lambda: self.search_var.set("")).pack(side=tk.LEFT)

        cols_p = ("code", "title", "topic", "reviewers", "scores", "total")
        self.paper_tree = self._create_tree_container(
            tab_papers,
            columns=cols_p,
            empty_text="Chưa có kết quả phân công.\nNhấn 'CHẠY PHÂN CÔNG (F5)' để bắt đầu.",
            action_text="Chạy phân công (F5)",
            action_cmd=self._on_run_clicked,
        )
        self.paper_tree.heading("code", text="Mã bài")
        self.paper_tree.heading("title", text="Tên bài báo")
        self.paper_tree.heading("topic", text="Chủ đề / Từ khóa")
        self.paper_tree.heading("reviewers", text="Chuyên gia được phân công")
        self.paper_tree.heading("scores", text="S_ij (TF-IDF)")
        self.paper_tree.heading("total", text="Tổng điểm")

        self.paper_tree.column("code", width=75, minwidth=65, anchor=tk.CENTER)
        self.paper_tree.column("title", width=240, minwidth=150, anchor=tk.W)
        self.paper_tree.column("topic", width=180, minwidth=120, anchor=tk.W)
        self.paper_tree.column("reviewers", width=160, minwidth=120, anchor=tk.W)
        self.paper_tree.column("scores", width=130, minwidth=100, anchor=tk.W)
        self.paper_tree.column("total", width=85, minwidth=70, anchor=tk.CENTER)
        self._set_tree_empty_state(self.paper_tree, True)

        # Tab 2: Reviewer loads
        tab_rev = ttk.Frame(self.notebook, padding=6)
        self.notebook.add(tab_rev, text="Thống kê tải chuyên gia")

        cols_r = ("code", "name", "expertise", "assigned", "capacity", "usage")
        self.rev_tree = self._create_tree_container(
            tab_rev,
            columns=cols_r,
            empty_text="Chưa có thống kê tải chuyên gia.\nNhấn 'CHẠY PHÂN CÔNG (F5)' để xem phân bổ tải.",
            action_text="Chạy phân công (F5)",
            action_cmd=self._on_run_clicked,
        )
        self.rev_tree.heading("code", text="Mã CG")
        self.rev_tree.heading("name", text="Tên chuyên gia")
        self.rev_tree.heading("expertise", text="Chuyên môn (Expertise)")
        self.rev_tree.heading("assigned", text="Số bài giao")
        self.rev_tree.heading("capacity", text="Năng lực C_j")
        self.rev_tree.heading("usage", text="Tỷ lệ tải (%)")

        self.rev_tree.column("code", width=80, minwidth=65, anchor=tk.CENTER)
        self.rev_tree.column("name", width=165, minwidth=120, anchor=tk.W)
        self.rev_tree.column("expertise", width=250, minwidth=150, anchor=tk.W)
        self.rev_tree.column("assigned", width=95, minwidth=75, anchor=tk.CENTER)
        self.rev_tree.column("capacity", width=95, minwidth=75, anchor=tk.CENTER)
        self.rev_tree.column("usage", width=95, minwidth=75, anchor=tk.CENTER)
        self._set_tree_empty_state(self.rev_tree, True)

        # Tab 3: Visualization
        tab_viz = ttk.Frame(self.notebook, padding=6)
        self.notebook.add(tab_viz, text="Trực quan phân công")
        self._build_viz_tab(tab_viz)

        # Tab 4: Comparison with actual Hugging Face assignments
        tab_cmp = ttk.Frame(self.notebook, padding=6)
        self.notebook.add(tab_cmp, text="Đối chiếu kết quả thực tế")
        self._build_comparison_tab(tab_cmp)

        # Tab 5: DB Viewer
        tab_db = ttk.Frame(self.notebook, padding=6)
        self.notebook.add(tab_db, text="Xem CSDL")
        self._build_db_viewer_tab(tab_db)

        self._tree_tooltip_key = None
        self._attach_tree_interactions(self.paper_tree, self._build_paper_row_detail)
        self._attach_tree_interactions(self.rev_tree, self._build_reviewer_row_detail)
        self._attach_tree_interactions(self.cmp_tree, self._build_compare_row_detail)
        self._attach_tree_interactions(self.db_tree, self._build_db_row_detail)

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
        self.viz_page_label = ttk.Label(ctrl, text="Trang 1")
        self.viz_page_label.pack(side=tk.LEFT, padx=6)
        ttk.Button(ctrl, text="Sau ▶", command=lambda: self._change_viz_page(1)).pack(side=tk.LEFT, padx=2)

        self.viz_canvas = tk.Canvas(parent, bg="white", highlightthickness=1, highlightbackground="#cccccc")
        self.viz_canvas.pack(fill=tk.BOTH, expand=True)
        self.viz_canvas.bind("<Configure>", lambda _e: self._draw_visualization())
        self.viz_canvas.bind("<Motion>", self._on_viz_hover)
        self.viz_canvas.bind("<Leave>", lambda _e: self._hide_viz_tooltip())
        self.viz_canvas.bind("<Button-1>", self._on_viz_click)

        self.viz_tooltip = None
        self.viz_tooltip_label = None
        self.viz_item_info = {}

    def _build_comparison_tab(self, parent):
        top_box = ttk.LabelFrame(parent, text="Chỉ số đối chiếu với phân công thực tế trên Hugging Face", padding=8)
        top_box.pack(fill=tk.X, pady=(0, 6))

        self.cmp_hit_var = tk.StringVar(value="Hit@K (bài có ít nhất 1 reviewer khớp): -")
        self.cmp_pairs_var = tk.StringVar(value="Số cặp khớp: -")
        self.cmp_prf_var = tk.StringVar(value="Precision / Recall / F1: -")

        ttk.Label(top_box, textvariable=self.cmp_hit_var, font=(TOKENS["font_family"], 9, "bold"), foreground=TOKENS["success"]).pack(
            side=tk.LEFT, padx=(0, 20)
        )
        ttk.Label(top_box, textvariable=self.cmp_pairs_var, font=(TOKENS["font_family"], 9, "bold")).pack(
            side=tk.LEFT, padx=(0, 20)
        )
        ttk.Label(top_box, textvariable=self.cmp_prf_var, foreground=TOKENS["primary"]).pack(side=tk.LEFT)

        ctrl = ttk.Frame(parent)
        ctrl.pack(fill=tk.X, pady=(0, 6))

        ttk.Label(ctrl, text="Tìm kiếm:").pack(side=tk.LEFT)
        self.cmp_search_var = tk.StringVar()
        self.cmp_search_var.trace_add("write", lambda *_: self._filter_compare_table())
        self.cmp_search_entry = ttk.Entry(ctrl, textvariable=self.cmp_search_var, width=28)
        self.cmp_search_entry.pack(side=tk.LEFT, padx=6)
        self.cmp_search_entry.bind("<Escape>", lambda _e: self.cmp_search_var.set(""))
        ttk.Button(ctrl, text="Xóa lọc", command=self._clear_compare_filters).pack(side=tk.LEFT, padx=(0, 8))

        self.cmp_only_match_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            ctrl,
            text="Chỉ hiện bài có khớp reviewer thực tế",
            variable=self.cmp_only_match_var,
            command=self._filter_compare_table,
        ).pack(side=tk.LEFT, padx=4)

        cols_c = ("code", "title", "algo", "actual", "matched", "status")
        self.cmp_tree = self._create_tree_container(
            parent,
            columns=cols_c,
            empty_text="Chưa có dữ liệu đối chiếu.\nNhấn 'CHẠY PHÂN CÔNG (F5)' để đối chiếu với Hugging Face.",
            action_text="Chạy phân công (F5)",
            action_cmd=self._on_run_clicked,
        )
        self.cmp_tree.heading("code", text="Mã bài")
        self.cmp_tree.heading("title", text="Tên bài báo")
        self.cmp_tree.heading("algo", text="Phân công của thuật toán")
        self.cmp_tree.heading("actual", text="Phân công thực tế (HF)")
        self.cmp_tree.heading("matched", text="Mã CG khớp")
        self.cmp_tree.heading("status", text="Đánh giá")

        self.cmp_tree.column("code", width=75, minwidth=65, anchor=tk.CENTER)
        self.cmp_tree.column("title", width=210, minwidth=140, anchor=tk.W)
        self.cmp_tree.column("algo", width=210, minwidth=140, anchor=tk.W)
        self.cmp_tree.column("actual", width=210, minwidth=140, anchor=tk.W)
        self.cmp_tree.column("matched", width=100, minwidth=80, anchor=tk.CENTER)
        self.cmp_tree.column("status", width=100, minwidth=80, anchor=tk.CENTER)
        self._set_tree_empty_state(self.cmp_tree, True)

    def _build_db_viewer_tab(self, parent):
        top = ttk.Frame(parent)
        top.pack(fill=tk.X, pady=(0, 6))

        ttk.Label(top, text="Chọn bảng:").pack(side=tk.LEFT)
        self.db_table_var = tk.StringVar(value="conferences")
        table_cb = ttk.Combobox(
            top,
            textvariable=self.db_table_var,
            values=[
                "conferences",
                "papers",
                "reviewers",
                "score",
                "run_history",
                "phan_cong",
                "actual_assignments",
            ],
            state="readonly",
            width=22,
        )
        table_cb.pack(side=tk.LEFT, padx=6)
        table_cb.bind("<<ComboboxSelected>>", lambda _e: self._on_db_table_change())

        ttk.Label(top, text="Lọc:").pack(side=tk.LEFT, padx=(8, 4))
        self.db_search_var = tk.StringVar()
        self.db_search_entry = ttk.Entry(top, textvariable=self.db_search_var, width=22)
        self.db_search_entry.pack(side=tk.LEFT)
        self.db_search_entry.bind("<Return>", lambda _e: self._on_db_table_change())
        self.db_search_entry.bind("<Escape>", lambda _e: (self.db_search_var.set(""), self._on_db_table_change()))
        ttk.Button(top, text="Tìm", command=self._on_db_table_change).pack(side=tk.LEFT, padx=4)
        ttk.Button(top, text="Xóa lọc", command=lambda: (self.db_search_var.set(""), self._on_db_table_change())).pack(side=tk.LEFT, padx=2)
        ttk.Button(top, text="Làm mới", command=self._refresh_db_viewer).pack(side=tk.LEFT, padx=2)

        ttk.Button(top, text="◀", width=3, command=lambda: self._change_db_page(-1)).pack(side=tk.RIGHT)
        self.db_page_label = ttk.Label(top, text="0 dòng")
        self.db_page_label.pack(side=tk.RIGHT, padx=6)
        ttk.Button(top, text="▶", width=3, command=lambda: self._change_db_page(1)).pack(side=tk.RIGHT)

        self.db_tree = self._create_tree_container(
            parent,
            empty_text="Bảng hiện tại chưa có bản ghi nào.",
            action_text="Làm mới",
            action_cmd=self._refresh_db_viewer,
        )

    def _toggle_ga_params(self):
        state = tk.NORMAL if self.method_var.get() == "GA" else tk.DISABLED
        for widget in (self.pop_entry, self.gen_entry, self.lambda_entry):
            widget.configure(state=state)

    def _load_conferences_and_data(self):
        self.conferences = get_conferences(DB_PATH)
        labels = [f"{c[1]} - {c[2]}" for c in self.conferences]
        self.conf_cb["values"] = labels
        if self.conferences:
            self.conf_cb.current(0)
            self.current_conf_id = self.conferences[0][0]
            self._load_db_into_ui()

    def _on_conference_changed(self, _event=None):
        idx = self.conf_cb.current()
        if idx < 0 or idx >= len(self.conferences):
            return
        self.current_conf_id = self.conferences[idx][0]
        self.last_result = None
        self.last_comparison = None
        self.paper_rows_cache = []
        self.compare_rows_cache = []
        self.viz_page = 0

        self.paper_tree.delete(*self.paper_tree.get_children())
        self.rev_tree.delete(*self.rev_tree.get_children())
        self.cmp_tree.delete(*self.cmp_tree.get_children())
        self._set_tree_empty_state(
            self.paper_tree, True,
            "Đã chuyển hội thảo.\nNhấn 'CHẠY PHÂN CÔNG (F5)' để xem kết quả.",
            "Chạy phân công (F5)", self._on_run_clicked,
        )
        self._set_tree_empty_state(
            self.rev_tree, True,
            "Đã chuyển hội thảo.\nNhấn 'CHẠY PHÂN CÔNG (F5)' để xem phân bổ tải.",
            "Chạy phân công (F5)", self._on_run_clicked,
        )
        self._set_tree_empty_state(
            self.cmp_tree, True,
            "Đã chuyển hội thảo.\nNhấn 'CHẠY PHÂN CÔNG (F5)' để đối chiếu với Hugging Face.",
            "Chạy phân công (F5)", self._on_run_clicked,
        )
        self.sum_method.set("Phương pháp: -")
        self.sum_score.set("Tổng độ phù hợp (Z*): -")
        self.sum_std.set("Độ lệch chuẩn tải (σ): -")
        self.sum_time.set("Thời gian chạy: -")
        self.sum_msg.set("Trạng thái: Đã chuyển hội thảo, nhấn F5 để chạy")
        self.sum_msg_lbl.configure(foreground=TOKENS["primary"])
        self.cmp_hit_var.set("Hit@K (bài có ít nhất 1 reviewer khớp): -")
        self.cmp_pairs_var.set("Số cặp khớp: -")
        self.cmp_prf_var.set("Precision / Recall / F1: -")

        self._load_db_into_ui()
        self._draw_visualization()

    def _load_db_into_ui(self):
        self.db_data = load_valid_data_from_db(self.current_conf_id, DB_PATH)
        n = len(self.db_data["papers"])
        m = len(self.db_data["reviewers"])
        valid_cnt = len(self.db_data["valid_pairs"])
        coi_cnt = self.db_data["coi_count"]
        act_cnt = self.db_data["actual_total"]
        self.db_status_var.set(
            f"CSDL: {n} bài báo | {m} chuyên gia | COI=1: {coi_cnt:,} | Hợp lệ: {valid_cnt:,} | Thực tế HF: {act_cnt:,}"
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
        code_to_idx = {r[1].upper(): idx for idx, r in enumerate(reviewers)}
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
                    raise ValueError(f"Định dạng C_j không hợp lệ ở dòng: '{line}' (dùng 'SWJR001: 6').")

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

    def _show_input_error(self, message: str):
        self.input_error_var.set(message)
        if not self.input_error_lbl.winfo_ismapped():
            self.input_error_lbl.pack(fill=tk.X, pady=(0, 6), before=self.input_status_lbl.master.master)

    def _clear_input_error(self):
        self.input_error_var.set("")
        if self.input_error_lbl.winfo_ismapped():
            self.input_error_lbl.pack_forget()

    def _set_busy_state(self, busy: bool, status_text: str | None = None):
        self.is_busy = busy
        state = tk.DISABLED if busy else tk.NORMAL
        self.run_btn.configure(state=state)
        self.rerun_btn.configure(state=state)
        self.regen_btn.configure(state=state)
        self.back_btn.configure(state=state)
        self.conf_cb.configure(state="disabled" if busy else "readonly")
        if busy:
            self.input_progress.start(12)
            self.progress_bar.start(12)
            self.configure(cursor="watch")
        else:
            self.input_progress.stop()
            self.progress_bar.stop()
            self.configure(cursor="")
        if status_text is not None:
            self.input_status_var.set(status_text)
            self.input_status_lbl.configure(foreground=TOKENS["primary"])
            self.sum_msg.set(status_text)
            self.sum_msg_lbl.configure(foreground=TOKENS["primary"])

    def _on_run_clicked(self):
        if self.is_busy:
            return
        self._clear_input_error()
        try:
            k1, k2, capacities, ga_params = self._parse_user_inputs()
        except ValueError as e:
            self._show_input_error(f"Lỗi đầu vào: {e}")
            messagebox.showerror("Lỗi dữ liệu đầu vào", str(e))
            return

        method = self.method_var.get()
        self._set_busy_state(True, f"Trạng thái: Đang chạy {method}, vui lòng đợi...")

        def worker():
            try:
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

                cmp_res = None
                if res.get("assignments"):
                    save_run_result(
                        self.current_conf_id,
                        res["method"],
                        k1,
                        k2,
                        res["total_score"],
                        res["load_std"],
                        res["runtime_sec"],
                        res["assignments"],
                        DB_PATH,
                    )
                    cmp_res = compare_with_actual(
                        self.db_data["papers"],
                        self.db_data["reviewers"],
                        res["assignments"],
                        self.db_data["actual_by_paper"],
                    )

                self.after(0, lambda: self._display_result(res, cmp_res, capacities))
            except Exception as exc:
                err_msg = str(exc)
                self.after(0, lambda: self._on_run_failed(err_msg))

        threading.Thread(target=worker, daemon=True).start()

    def _on_run_failed(self, err_msg: str):
        self._set_busy_state(False)
        msg = f"Trạng thái: Lỗi khi chạy thuật toán — {err_msg}"
        self.input_status_var.set(msg)
        self.input_status_lbl.configure(foreground=TOKENS["danger"])
        self.sum_msg.set(msg)
        self.sum_msg_lbl.configure(foreground=TOKENS["danger"])
        messagebox.showerror("Lỗi thực thi", f"Không thể hoàn tất phân công:\n{err_msg}")

    def _display_result(self, res, cmp_res, capacities):
        self._set_busy_state(False)
        self.last_result = res
        self.last_comparison = cmp_res
        self.last_capacities = capacities

        if not res.get("feasible") and "assignments" not in res:
            self.sum_method.set(f"Phương pháp: {self.method_var.get()}")
            self.sum_score.set("Tổng độ phù hợp (Z*): Vô nghiệm")
            self.sum_std.set("Độ lệch chuẩn tải (σ): -")
            self.sum_time.set(f"Thời gian chạy: {res['runtime_sec']:.4f} s")
            msg = f"Trạng thái: {res['message']}"
            self.input_status_var.set(msg)
            self.input_status_lbl.configure(foreground=TOKENS["danger"])
            self.sum_msg.set(msg)
            self.sum_msg_lbl.configure(foreground=TOKENS["danger"])
            messagebox.showwarning("Không khả thi", res["message"])
            return

        self.sum_method.set(f"Phương pháp: {res['method']}")
        self.sum_score.set(f"Tổng độ phù hợp (Z*): {res['total_score']:.2f}")
        self.sum_std.set(f"Độ lệch chuẩn tải (σ): {res['load_std']:.4f}")
        self.sum_time.set(f"Thời gian chạy: {res['runtime_sec']:.4f} s")
        ok_msg = f"Trạng thái: {res['message']} (Đã lưu vào CSDL)"
        self.input_status_var.set(ok_msg)
        self.input_status_lbl.configure(foreground=TOKENS["success"])
        self.sum_msg.set(ok_msg)
        self.sum_msg_lbl.configure(foreground=TOKENS["success"])

        rev_map = {r[0]: r[1] for r in self.db_data["reviewers"]}
        by_paper = {}
        for p_id, r_id, sim in res["assignments"]:
            by_paper.setdefault(p_id, []).append((rev_map[r_id], sim))

        self.paper_rows_cache = []
        for p in self.db_data["papers"]:
            p_id, code, title, topic = p[0], p[1], p[2], p[3]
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
            tag = "overload" if assigned > cap else ("even" if idx % 2 else "odd")
            self.rev_tree.insert("", tk.END, values=(code, name, expertise, assigned, cap, pct), tags=(tag,))
        self._set_tree_empty_state(self.rev_tree, len(self.db_data["reviewers"]) == 0, "Không có chuyên gia nào trong hội thảo này.")

        if cmp_res:
            self.cmp_hit_var.set(
                f"Hit@K: {cmp_res['hit_papers']}/{cmp_res['total_papers_with_actual']} "
                f"({cmp_res['hit_rate'] * 100:.1f}%)"
            )
            self.cmp_pairs_var.set(
                f"Cặp khớp: {cmp_res['matched_pairs']}/{cmp_res['total_actual_pairs']} thực tế "
                f"(trên {cmp_res['total_algo_pairs']} cặp phân công)"
            )
            self.cmp_prf_var.set(
                f"Precision: {cmp_res['precision'] * 100:.1f}% | "
                f"Recall: {cmp_res['recall'] * 100:.1f}% | "
                f"F1: {cmp_res['f1'] * 100:.1f}%"
            )
            self.compare_rows_cache = cmp_res["rows"]
            self._filter_compare_table()
        else:
            self.compare_rows_cache = []
            self.cmp_tree.delete(*self.cmp_tree.get_children())
            self._set_tree_empty_state(self.cmp_tree, True, "Không có dữ liệu đối chiếu thực tế cho hội thảo này.")

        self._draw_visualization()
        self._refresh_db_viewer()
        self._show_result_screen()

    def _clear_compare_filters(self):
        self.cmp_search_var.set("")
        self.cmp_only_match_var.set(False)
        self._filter_compare_table()

    def _filter_paper_table(self):
        query = self.search_var.get().strip().lower()
        self.paper_tree.delete(*self.paper_tree.get_children())
        if not self.paper_rows_cache:
            self._set_tree_empty_state(
                self.paper_tree, True,
                "Chưa có kết quả phân công.\nNhấn 'CHẠY PHÂN CÔNG (F5)' để bắt đầu.",
                "Chạy phân công (F5)", self._on_run_clicked,
            )
            return

        count = 0
        for row in self.paper_rows_cache:
            if not query or any(query in str(cell).lower() for cell in row[:4]):
                tag = "even" if count % 2 else "odd"
                self.paper_tree.insert("", tk.END, values=row, tags=(tag,))
                count += 1

        if count == 0:
            self._set_tree_empty_state(
                self.paper_tree, True,
                f"Không tìm thấy bài báo nào khớp \"{self.search_var.get().strip()}\".",
                "Xóa bộ lọc", lambda: self.search_var.set(""),
            )
        else:
            self._set_tree_empty_state(self.paper_tree, False)

    def _filter_compare_table(self):
        query = self.cmp_search_var.get().strip().lower()
        only_match = self.cmp_only_match_var.get()
        self.cmp_tree.delete(*self.cmp_tree.get_children())
        if not self.compare_rows_cache:
            self._set_tree_empty_state(
                self.cmp_tree, True,
                "Chưa có dữ liệu đối chiếu.\nNhấn 'CHẠY PHÂN CÔNG (F5)' để đối chiếu với Hugging Face.",
                "Chạy phân công (F5)", self._on_run_clicked,
            )
            return

        count = 0
        for row in self.compare_rows_cache:
            if only_match and row[4] == "-":
                continue
            if not query or any(query in str(cell).lower() for cell in row[:5]):
                tag = "match" if row[4] != "-" else ("even" if count % 2 else "odd")
                self.cmp_tree.insert("", tk.END, values=row, tags=(tag,))
                count += 1

        if count == 0:
            self._set_tree_empty_state(
                self.cmp_tree, True,
                "Không có bài báo nào khớp bộ lọc đối chiếu hiện tại.",
                "Xóa bộ lọc", self._clear_compare_filters,
            )
        else:
            self._set_tree_empty_state(self.cmp_tree, False)

    def _change_viz_page(self, delta: int):
        if not self.db_data or not self.db_data["papers"]:
            return
        max_page = max(0, (len(self.db_data["papers"]) - 1) // self.viz_page_size)
        self.viz_page = max(0, min(max_page, self.viz_page + delta))
        self._draw_visualization()

    def _draw_visualization(self):
        canvas = self.viz_canvas
        canvas.delete("all")
        self.viz_item_info.clear()
        self._hide_viz_tooltip()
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

    def _truncate_text(self, text: str, max_len: int) -> str:
        text = (text or "").strip()
        if len(text) <= max_len:
            return text
        return text[: max(3, max_len - 3)] + "..."

    def _find_viz_tag_at(self, x: int, y: int) -> str | None:
        items = self.viz_canvas.find_overlapping(x - 3, y - 3, x + 3, y + 3)
        for item_id in reversed(items):
            for tag in self.viz_canvas.gettags(item_id):
                if tag in self.viz_item_info:
                    return tag
        return None

    def _on_viz_hover(self, event):
        tag = self._find_viz_tag_at(event.x, event.y)
        if not tag:
            self._hide_viz_tooltip()
            self.viz_canvas.configure(cursor="")
            return

        self.viz_canvas.configure(cursor="hand2")
        info = self.viz_item_info[tag]
        self._show_tooltip_at(event.x_root + 14, event.y_root + 14, info["tooltip"])

    def _show_tooltip_at(self, rx: int, ry: int, text: str):
        if self.viz_tooltip is None or not self.viz_tooltip.winfo_exists():
            self.viz_tooltip = tk.Toplevel(self)
            self.viz_tooltip.wm_overrideredirect(True)
            self.viz_tooltip.attributes("-topmost", True)
            self.viz_tooltip_label = tk.Label(
                self.viz_tooltip,
                text=text,
                justify=tk.LEFT,
                background="#fffde7",
                foreground="#222222",
                relief=tk.SOLID,
                borderwidth=1,
                padx=8,
                pady=6,
                font=("Segoe UI", 8),
                wraplength=460,
            )
            self.viz_tooltip_label.pack()
        else:
            self.viz_tooltip_label.configure(text=text)

        self.viz_tooltip.wm_geometry(f"+{rx}+{ry}")
        self.viz_tooltip.deiconify()

    def _hide_viz_tooltip(self):
        self._tree_tooltip_key = None
        if self.viz_tooltip is not None and self.viz_tooltip.winfo_exists():
            self.viz_tooltip.withdraw()

    def _attach_tree_interactions(self, tree: ttk.Treeview, detail_builder):
        """Attach hover tooltip (full cell text) and click detail popup to a Treeview."""
        def on_motion(event):
            if tree.identify_region(event.x, event.y) != "cell":
                self._hide_viz_tooltip()
                tree.configure(cursor="")
                return
            row_id = tree.identify_row(event.y)
            col_ref = tree.identify_column(event.x)
            if not row_id or not col_ref:
                self._hide_viz_tooltip()
                tree.configure(cursor="")
                return
            col_idx = int(col_ref[1:]) - 1
            values = tree.item(row_id, "values")
            if col_idx < 0 or col_idx >= len(values):
                self._hide_viz_tooltip()
                return
            tree.configure(cursor="hand2")
            key = (id(tree), row_id, col_idx)
            col_key = tree["columns"][col_idx]
            col_title = tree.heading(col_key, "text") or col_key
            cell_val = str(values[col_idx])
            if key != self._tree_tooltip_key:
                self._tree_tooltip_key = key
                tip = f"[{col_title}]\n{cell_val}\n\n(Click chuột vào dòng để xem toàn bộ thông tin)"
                self._show_tooltip_at(event.x_root + 14, event.y_root + 14, tip)
            elif self.viz_tooltip is not None and self.viz_tooltip.winfo_exists():
                self.viz_tooltip.wm_geometry(f"+{event.x_root + 14}+{event.y_root + 14}")

        def on_click(event):
            if tree.identify_region(event.x, event.y) != "cell":
                return
            row_id = tree.identify_row(event.y)
            if not row_id:
                return
            values = tree.item(row_id, "values")
            if not values:
                return
            self._hide_viz_tooltip()
            title, body = detail_builder(tree, values)
            self._show_detail_popup(title, body)

        def on_activate_selected(_event=None):
            sel = tree.selection()
            if not sel:
                return
            values = tree.item(sel[0], "values")
            if not values:
                return
            self._hide_viz_tooltip()
            title, body = detail_builder(tree, values)
            self._show_detail_popup(title, body)

        tree.bind("<Motion>", on_motion)
        tree.bind("<Leave>", lambda _e: (self._hide_viz_tooltip(), tree.configure(cursor="")))
        tree.bind("<ButtonRelease-1>", on_click)
        tree.bind("<Return>", on_activate_selected)
        tree.bind("<space>", on_activate_selected)

    def _build_paper_row_detail(self, _tree, values) -> tuple[str, str]:
        p_code = str(values[0])
        paper = next((p for p in self.db_data["papers"] if p[1] == p_code), None)
        if not paper:
            return f"Chi tiết {p_code}", "\n".join(str(v) for v in values)
        p_id, code, title, topic, author, p_time, abstract = paper
        rev_map = {r[0]: (r[1], r[2], r[3]) for r in self.db_data["reviewers"]}
        assigned_lines = []
        if self.last_result and "assignments" in self.last_result:
            for pid, rid, sim in self.last_result["assignments"]:
                if pid == p_id and rid in rev_map:
                    rc, rn, rexp = rev_map[rid]
                    assigned_lines.append(f"  - {rc} ({rn}) | S_ij = {sim:.4f}\n    Chuyên môn: {rexp}")
        act_lines = []
        for rid, sug in self.db_data["actual_by_paper"].get(p_id, []):
            if rid in rev_map:
                rc, rn, rexp = rev_map[rid]
                sug_txt = f" [{sug}]" if sug else ""
                act_lines.append(f"  - {rc} ({rn}){sug_txt}\n    Chuyên môn: {rexp}")
        body = (
            f"MÃ BÀI: {code}\n"
            f"TIÊU ĐỀ:\n{title}\n\n"
            f"CHỦ ĐỀ / TỪ KHÓA (TOPIC):\n{topic}\n\n"
            f"TÁC GIẢ: {author}\n"
            f"THỜI GIAN: {p_time or '-'}\n"
            f"TỔNG ĐIỂM PHÂN CÔNG: {values[5]}\n\n"
            f"CHUYÊN GIA ĐƯỢC PHÂN CÔNG (THUẬT TOÁN):\n"
            + ("\n".join(assigned_lines) if assigned_lines else "  (Chưa có)")
            + "\n\nREVIEWER THỰC TẾ (HUGGING FACE):\n"
            + ("\n".join(act_lines) if act_lines else "  (Không có dữ liệu)")
            + f"\n\nTÓM TẮT (ABSTRACT):\n{abstract or '(Không có tóm tắt)'}"
        )
        return f"Chi tiết bài báo {code}", body

    def _build_reviewer_row_detail(self, _tree, values) -> tuple[str, str]:
        r_code = str(values[0])
        rev = next((r for r in self.db_data["reviewers"] if r[1] == r_code), None)
        if not rev:
            return f"Chi tiết {r_code}", "\n".join(str(v) for v in values)
        r_id, code, name, expertise, _def_cap = rev
        paper_map = {p[0]: (p[1], p[2], p[3]) for p in self.db_data["papers"]}
        assigned_lines = []
        if self.last_result and "assignments" in self.last_result:
            for pid, rid, sim in self.last_result["assignments"]:
                if rid == r_id and pid in paper_map:
                    pc, pt, ptopic = paper_map[pid]
                    assigned_lines.append(f"  - {pc}: {pt}\n    Topic: {ptopic} | S_ij = {sim:.4f}")
        body = (
            f"MÃ CHUYÊN GIA: {code}\n"
            f"HỌ TÊN: {name}\n"
            f"SỐ BÀI GIAO / NĂNG LỰC C_j: {values[3]} / {values[4]} ({values[5]})\n\n"
            f"CHUYÊN MÔN (EXPERTISE):\n{expertise}\n\n"
            f"DANH SÁCH BÀI BÁO ĐƯỢC GIAO ({len(assigned_lines)} bài):\n"
            + ("\n".join(assigned_lines) if assigned_lines else "  (Không có bài nào)")
        )
        return f"Chi tiết chuyên gia {code}", body

    def _build_compare_row_detail(self, _tree, values) -> tuple[str, str]:
        p_code, p_title, algo_str, act_str, match_str, status_str = values
        paper = next((p for p in self.db_data["papers"] if p[1] == p_code), None)
        topic = paper[3] if paper else "-"
        abstract = paper[6] if paper else "-"
        body = (
            f"MÃ BÀI: {p_code}\n"
            f"TIÊU ĐỀ:\n{p_title}\n\n"
            f"CHỦ ĐỀ (TOPIC):\n{topic}\n\n"
            f"ĐÁNH GIÁ ĐỐI CHIẾU: {status_str} (Mã CG khớp: {match_str})\n\n"
            f"PHÂN CÔNG CỦA THUẬT TOÁN:\n{algo_str or '(Không có)'}\n\n"
            f"PHÂN CÔNG THỰC TẾ (HUGGING FACE):\n{act_str or '(Không có)'}\n\n"
            f"TÓM TẮT (ABSTRACT):\n{abstract or '(Không có tóm tắt)'}"
        )
        return f"Đối chiếu bài báo {p_code}", body

    def _build_db_row_detail(self, tree, values) -> tuple[str, str]:
        table = self.db_table_var.get()
        cols = tree["columns"]
        lines = [f"{col}:\n{val}" for col, val in zip(cols, values)]
        return f"Chi tiết bản ghi bảng '{table}'", "\n\n".join(lines)

    def _on_viz_click(self, event):
        tag = self._find_viz_tag_at(event.x, event.y)
        if not tag:
            return
        self._hide_viz_tooltip()
        info = self.viz_item_info[tag]
        self._show_detail_popup(info["detail_title"], info["detail_body"])

    def _show_detail_popup(self, title: str, body: str):
        win = tk.Toplevel(self)
        win.title(title)
        win.geometry("680x460")
        win.minsize(480, 320)
        win.transient(self)

        frame = ttk.Frame(win, padding=12)
        frame.pack(fill=tk.BOTH, expand=True)

        txt = ScrolledText(frame, wrap=tk.WORD, font=("Segoe UI", 10))
        txt.pack(fill=tk.BOTH, expand=True, pady=(0, 8))
        txt.insert("1.0", body)
        txt.configure(state=tk.DISABLED)

        ttk.Button(frame, text="Đóng (Esc)", command=win.destroy).pack(anchor=tk.E)
        win.bind("<Escape>", lambda _e: win.destroy())
        win.focus_set()

    def _draw_bipartite_graph(self, canvas: tk.Canvas, w: int, h: int):
        papers = self.db_data["papers"]
        if not papers:
            return
        reviewers = self.db_data["reviewers"]
        rev_by_id = {r[0]: (idx, r) for idx, r in enumerate(reviewers)}
        paper_by_id = {p[0]: p for p in papers}
        loads = self.last_result["loads"]

        start = self.viz_page * self.viz_page_size
        end = min(len(papers), start + self.viz_page_size)
        total_pages = (len(papers) - 1) // self.viz_page_size + 1
        self.viz_page_label.config(
            text=f"Trang {self.viz_page + 1}/{total_pages} ({papers[start][1]}–{papers[end - 1][1]})"
        )

        sub_papers = papers[start:end]
        sub_pids = {p[0] for p in sub_papers}

        # Precompute assignment lookups for detail popups
        assigned_by_paper: dict[int, list[tuple[int, float]]] = {}
        assigned_by_rev: dict[int, list[tuple[int, float]]] = {}
        for p_id, r_id, sim in self.last_result["assignments"]:
            assigned_by_paper.setdefault(p_id, []).append((r_id, sim))
            assigned_by_rev.setdefault(r_id, []).append((p_id, sim))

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

        canvas.create_text(20, 16, anchor=tk.W, text="ĐỒ THỊ PHÂN CÔNG HAI PHÍA (P → R)", font=("Segoe UI", 10, "bold"), fill="#1f4e79")
        canvas.create_text(
            20,
            34,
            anchor=tk.W,
            text="Di chuột lên nút/nhãn để xem phần bị ẩn | Click chuột để mở thông tin đầy đủ",
            font=("Segoe UI", 8, "italic"),
            fill="#555555",
        )
        canvas.create_line(w - 360, 18, w - 320, 18, fill="#1b7f37", width=2.5)
        canvas.create_text(w - 315, 18, anchor=tk.W, text="Phân công (x_ij=1)", font=("Segoe UI", 8))
        canvas.create_line(w - 200, 18, w - 160, 18, fill="#d93025", width=1.2, dash=(4, 3))
        canvas.create_text(w - 155, 18, anchor=tk.W, text="Xung đột COI=1", font=("Segoe UI", 8))

        left_x = max(250, min(370, int(w * 0.34)))
        right_x = min(w - 280, max(left_x + 170, int(w * 0.60)))
        top_y = 54
        usable_h = max(200, h - 72)

        max_topic_chars = max(22, int((left_x - 80) / 6.2))
        max_exp_chars = max(20, int((w - right_x - 190) / 6.0))

        p_coords = {}
        p_step = usable_h / max(1, len(sub_papers))
        for idx, p in enumerate(sub_papers):
            p_id, p_code, p_title, p_topic, p_author, p_time, p_abstract = p
            y = top_y + (idx + 0.5) * p_step
            p_coords[p_id] = (left_x, y)

            short_topic = self._truncate_text(p_topic, max_topic_chars)
            tag = f"p_{p_id}"
            canvas.create_text(
                left_x - 14,
                y,
                anchor=tk.E,
                text=f"{p_code} [{short_topic}]",
                font=("Segoe UI", 8),
                fill="#222222",
                tags=(tag,),
            )
            canvas.create_oval(
                left_x - 7, y - 7, left_x + 7, y + 7,
                fill="#4a90d9", outline="#1f4e79", tags=(tag,)
            )

            rev_lines = [
                f"  - {rev_by_id[rid][1][1]} ({rev_by_id[rid][1][2]}) | S_ij = {sim:.4f}\n    Chuyên môn: {rev_by_id[rid][1][3]}"
                for rid, sim in sorted(assigned_by_paper.get(p_id, []), key=lambda x: -x[1])
            ]
            act_list = self.db_data["actual_by_paper"].get(p_id, [])
            act_lines = [
                f"  - {rev_by_id[rid][1][1]} ({rev_by_id[rid][1][2]})"
                + (f" [{sug}]" if sug else "")
                + f"\n    Chuyên môn: {rev_by_id[rid][1][3]}"
                for rid, sug in act_list if rid in rev_by_id
            ]
            self.viz_item_info[tag] = {
                "tooltip": (
                    f"Bài báo: {p_code}\n"
                    f"Tiêu đề: {p_title}\n"
                    f"Topic: {p_topic}\n"
                    f"Tác giả: {p_author}\n"
                    f"(Click để xem toàn bộ thông tin & Abstract)"
                ),
                "detail_title": f"Chi tiết bài báo {p_code}",
                "detail_body": (
                    f"MÃ BÀI: {p_code}\n"
                    f"TIÊU ĐỀ:\n{p_title}\n\n"
                    f"TOPIC / TỪ KHÓA:\n{p_topic}\n\n"
                    f"TÁC GIẢ: {p_author}\n"
                    f"THỜI GIAN: {p_time or '-'}\n\n"
                    f"REVIEWER ĐƯỢC PHÂN CÔNG (THUẬT TOÁN):\n"
                    + ("\n".join(rev_lines) if rev_lines else "  (Chưa có)")
                    + "\n\nREVIEWER THỰC TẾ (HUGGING FACE):\n"
                    + ("\n".join(act_lines) if act_lines else "  (Không có dữ liệu)")
                    + f"\n\nTÓM TẮT (ABSTRACT):\n{p_abstract or '(Không có tóm tắt)'}"
                ),
            }

        r_coords = {}
        r_step = usable_h / max(1, len(sub_reviewers))
        for idx, r in enumerate(sub_reviewers):
            r_id, r_code, r_name, r_exp, r_def_cap = r
            r_idx = rev_by_id[r_id][0]
            y = top_y + (idx + 0.5) * r_step
            r_coords[r_id] = (right_x, y)
            cap = self.last_capacities[r_idx] if self.last_capacities else r_def_cap

            short_name = self._truncate_text(r_name, 18)
            short_exp = self._truncate_text(r_exp, max_exp_chars)
            tag = f"r_{r_id}"
            canvas.create_text(
                right_x + 14,
                y,
                anchor=tk.W,
                text=f"{r_code} {short_name} ({loads[r_idx]}/{cap}) [{short_exp}]",
                font=("Segoe UI", 8),
                fill="#222222",
                tags=(tag,),
            )
            canvas.create_oval(
                right_x - 7, y - 7, right_x + 7, y + 7,
                fill="#f4b400", outline="#b06000", tags=(tag,)
            )

            p_lines = [
                f"  - {paper_by_id[pid][1]}: {paper_by_id[pid][2]}\n    Topic: {paper_by_id[pid][3]} | S_ij = {sim:.4f}"
                for pid, sim in sorted(assigned_by_rev.get(r_id, []), key=lambda x: -x[1])
                if pid in paper_by_id
            ]
            self.viz_item_info[tag] = {
                "tooltip": (
                    f"Chuyên gia: {r_code} - {r_name}\n"
                    f"Tải: {loads[r_idx]}/{cap}\n"
                    f"Chuyên môn (Expertise): {r_exp}\n"
                    f"(Click để xem chi tiết & danh sách bài được giao)"
                ),
                "detail_title": f"Chi tiết chuyên gia {r_code}",
                "detail_body": (
                    f"MÃ CHUYÊN GIA: {r_code}\n"
                    f"HỌ TÊN: {r_name}\n"
                    f"TẢI PHẢN BIỆN: {loads[r_idx]} / {cap} bài\n\n"
                    f"CHUYÊN MÔN (EXPERTISE):\n{r_exp}\n\n"
                    f"DANH SÁCH BÀI BÁO ĐƯỢC GIAO ({len(p_lines)} bài):\n"
                    + ("\n".join(p_lines) if p_lines else "  (Không có bài nào)")
                ),
            }

        if self.show_coi_var.get():
            for p_id, r_id in coi_pairs:
                if p_id in p_coords and r_id in r_coords:
                    x1, y1 = p_coords[p_id]
                    x2, y2 = r_coords[r_id]
                    canvas.create_line(x1 + 7, y1, x2 - 7, y2, fill="#e67c73", width=1, dash=(4, 3))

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
        if m == 0:
            return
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

        canvas.create_line(pad_l, pad_t, pad_l, pad_t + plot_h, fill="#444444")
        canvas.create_line(pad_l, pad_t + plot_h, pad_l + plot_w, pad_t + plot_h, fill="#444444")
        for tick in range(0, max_val + 1, max(1, max_val // 5)):
            y = pad_t + plot_h - (tick / max_val) * plot_h
            canvas.create_line(pad_l, y, pad_l + plot_w, y, fill="#eeeeee")
            canvas.create_text(pad_l - 8, y, anchor=tk.E, text=str(tick), font=("Segoe UI", 8))

        bar_w = plot_w / m
        step_lbl = max(1, m // 12)
        for j in range(m):
            r_id, r_code, r_name, r_exp, _ = self.db_data["reviewers"][j]
            x0 = pad_l + j * bar_w + 1
            x1 = pad_l + (j + 1) * bar_w - 1
            y_val = pad_t + plot_h - (loads[j] / max_val) * plot_h
            color = "#d93025" if loads[j] > caps[j] else "#4285f4"
            tag = f"rc_{r_id}"
            canvas.create_rectangle(x0, y_val, max(x0 + 1, x1), pad_t + plot_h, fill=color, outline="", tags=(tag,))

            y_cap = pad_t + plot_h - (caps[j] / max_val) * plot_h
            canvas.create_line(x0, y_cap, max(x0 + 1, x1), y_cap, fill="#d93025", width=2)

            self.viz_item_info[tag] = {
                "tooltip": (
                    f"{r_code} - {r_name}\n"
                    f"Tải: {loads[j]}/{caps[j]}\n"
                    f"Chuyên môn: {r_exp}\n"
                    f"(Click để xem đầy đủ)"
                ),
                "detail_title": f"Chi tiết chuyên gia {r_code}",
                "detail_body": (
                    f"MÃ CHUYÊN GIA: {r_code}\n"
                    f"HỌ TÊN: {r_name}\n"
                    f"TẢI PHẢN BIỆN: {loads[j]} / {caps[j]} bài\n\n"
                    f"CHUYÊN MÔN (EXPERTISE):\n{r_exp}"
                ),
            }

            if j % step_lbl == 0:
                canvas.create_text((x0 + x1) / 2, pad_t + plot_h + 12, text=r_code, font=("Segoe UI", 7))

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
            self.db_tree.column(c, width=140, minwidth=80, anchor=tk.W)
        for idx, row in enumerate(rows):
            tag = "even" if idx % 2 else "odd"
            self.db_tree.insert("", tk.END, values=row, tags=(tag,))

        if not rows:
            if search.strip():
                self._set_tree_empty_state(
                    self.db_tree, True,
                    f"Không có bản ghi nào trong '{table}' khớp \"{search.strip()}\".",
                    "Xóa lọc", lambda: (self.db_search_var.set(""), self._on_db_table_change()),
                )
            else:
                self._set_tree_empty_state(
                    self.db_tree, True,
                    f"Bảng '{table}' hiện đang trống.",
                    "Làm mới", self._refresh_db_viewer,
                )
        else:
            self._set_tree_empty_state(self.db_tree, False)

    def _on_regenerate_db(self):
        if self.is_busy:
            return
        if not messagebox.askyesno(
            "Xác nhận",
            "Tải lại và xây dựng lại CSDL từ dữ liệu Hugging Face (SemanticWebJournal & F1000Journal)?",
        ):
            return
        self._set_busy_state(True, "Trạng thái: Đang tải lại CSDL từ Hugging Face...")

        def worker():
            try:
                build_database_from_huggingface(DB_PATH, use_cache=False)
                self.after(0, self._on_regenerate_done)
            except Exception as exc:
                err_msg = str(exc)
                self.after(0, lambda: self._on_regenerate_failed(err_msg))

        threading.Thread(target=worker, daemon=True).start()

    def _on_regenerate_done(self):
        self._set_busy_state(False, "Trạng thái: Đã xây dựng lại CSDL từ Hugging Face thành công")
        self.sum_msg_lbl.configure(foreground=TOKENS["success"])
        self._load_conferences_and_data()
        self._refresh_db_viewer()
        messagebox.showinfo("Hoàn tất", "Đã xây dựng lại CSDL từ Hugging Face thành công!")

    def _on_regenerate_failed(self, err_msg: str):
        self._set_busy_state(False, f"Trạng thái: Lỗi tải lại CSDL — {err_msg}")
        self.sum_msg_lbl.configure(foreground=TOKENS["danger"])
        messagebox.showerror("Lỗi tải CSDL", f"Không thể tải lại dữ liệu từ Hugging Face:\n{err_msg}")

    def _on_export_csv(self):
        if not self.paper_rows_cache:
            messagebox.showinfo("Thông báo", "Chưa có kết quả để xuất.")
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".csv",
            filetypes=[("CSV files", "*.csv")],
            initialfile="ket_qua_phan_cong_final.csv",
        )
        if not path:
            return
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow(["Ma bai", "Ten bai bao", "Chu de", "Chuyen gia duoc phan cong", "S_ij (TF-IDF)", "Tong diem"])
            writer.writerows(self.paper_rows_cache)
        messagebox.showinfo("Thành công", f"Đã xuất kết quả ra {path}")


if __name__ == "__main__":
    app = ReviewerAssignmentApp()
    app.mainloop()
