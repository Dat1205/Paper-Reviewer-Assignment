# Hệ Trợ Giúp Quyết Định: Phân Công Phản Biện Bài Báo Khoa Học (`Final`)

Ứng dụng **Hệ trợ giúp quyết định (DSS)** hỗ trợ ban chương trình phân công chuyên gia phản biện cho các bài báo khoa học dựa trên dữ liệu thực tế từ **Hugging Face** ([Reviewerly/RottenReviews](https://huggingface.co/datasets/Reviewerly/RottenReviews)), kết hợp **SQLite**, hai phương pháp giải (**ILP/LP** và **GA + Tối ưu cục bộ**) và giao diện desktop **Tkinter/ttk**.

---

## 1. Dữ liệu thực tế & Tiền xử lý (`Final/db_setup.py`)

Ứng dụng sử dụng hai tập dữ liệu phản biện khoa học công khai (có danh tính phản biện để đối chiếu thực tế):
- **`SWJ` (`SemanticWebJournal`):** **300 bài báo**, **346 chuyên gia**, **497** cặp phân công thực tế.
- **`F1000` (`F1000Journal`):** **500 bài báo**, **893 chuyên gia**, **909** cặp phân công thực tế.

Quy trình xử lý dữ liệu:
- **Độ phù hợp chuyên môn ($S_{ij} \in [0, 1]$):** Tính bằng **TF-IDF Cosine Similarity** giữa văn bản bài báo (`title`, `topic`, `abstract`) và hồ sơ chuyên môn (`expertise`) của chuyên gia.
- **Xung đột lợi ích ($\mathrm{COI}_{ij} \in \{0, 1\}$):** Tự động phát hiện trùng tên giữa tác giả bài báo và chuyên gia phản biện, đồng thời giữ khả năng bổ sung `coi_rate = 0.10` (~10% COI ngẫu nhiên, mặc định `seed = 42`) cho kịch bản kiểm thử. Các cặp `COI = 1` được lọc trực tiếp ở mức truy vấn SQL trước khi giải.
- **CSDL SQLite (`Final/conference_dss.db`):** Lưu 7 bảng (`conferences`, `papers`, `reviewers`, `score`, `run_history`, `phan_cong`, `actual_assignments`) kèm bộ đệm JSON ngoại tuyến trong `Final/hf_cache/`.

---

## 2. Mô hình toán học

Cho tập $n$ bài báo $P = \{p_1, \dots, p_n\}$, $m$ chuyên gia $R = \{r_1, \dots, r_m\}$ và tập cặp hợp lệ $\mathcal{E} = \{(i, j) : \mathrm{COI}_{ij} = 0\}$:

- **Tham số người dùng nhập:**
  - $K_1, K_2$: Số lượng phản biện tối thiểu và tối đa cho mỗi bài báo ($1 \le K_1 \le K_2$).
  - $C_j$: Năng lực tối đa (số bài nhiều nhất có thể nhận) của từng chuyên gia $r_j$.
- **Hàm mục tiêu & Ràng buộc:**
  $$\max Z = \sum_{(i,j) \in \mathcal{E}} S_{ij} x_{ij}$$
  thỏa mãn:
  - $K_1 \le \sum_{j=1}^m x_{ij} \le K_2 \quad \forall i \in \{1, \dots, n\}$
  - $\sum_{i=1}^n x_{ij} \le C_j \quad \forall j \in \{1, \dots, m\}$
  - $x_{ij} \in \{0, 1\}$, và $x_{ij} = 0$ nếu $\mathrm{COI}_{ij} = 1$.

---

## 3. Hai phương pháp giải (`Final/solvers.py`)

1. **ILP/LP (`solve_ilp_lp`):**
   - Giải bài toán quy hoạch tuyến tính nới lỏng (LP relaxation) bằng bộ giải **HiGHS** (`scipy.optimize.linprog` trên ma trận thưa CSC).
   - Do mô hình cơ bản có cấu trúc đồ thị hai phía với ma trận ràng buộc **hoàn toàn đơn môđun (TU)**, nghiệm LP tự nhiên nguyên $\{0, 1\}$ và cho nghiệm tối ưu toàn cục về $Z^*$ trong thời gian đa thức (tự động chuyển sang `scipy.optimize.milp` nếu phát hiện thành phần phân số).
2. **Giải thuật di truyền kết hợp Tối ưu cục bộ (`solve_ga_local_search`):**
   - Mã hóa cá thể theo danh sách chuyên gia hợp lệ từng bài, tự động bảo toàn `COI = 0` và định mức $[K_1, K_2]$.
   - Bổ sung **mục tiêu phụ cân bằng tải** với trọng số $\lambda$:
     $$\text{Fitness} = \sum S_{ij} x_{ij} - \lambda \sum_{j=1}^m (L_j - \bar{L})^2 - M \sum_{j=1}^m \max(0, L_j - C_j)$$
   - Kết hợp **Local Search** gồm sửa quá tải (`repair_overload`) và hoán đổi cục bộ 1-swap để cân bằng tải giữa các chuyên gia.

---

## 4. Giao diện ứng dụng (`Final/app.py`)

Ứng dụng tách biệt rõ **Màn hình nhập liệu** và **Màn hình xem kết quả**:
- **Màn hình nhập liệu:** Chọn hội thảo/tạp chí (`SWJ` / `F1000`), chọn thuật toán (`ILP/LP` hoặc `GA + Tối ưu cục bộ` kèm `Quần thể`, `Thế hệ`, $\lambda$), nhập $K_1, K_2$ và chỉnh năng lực $C_j$. Có kiểm tra dữ liệu đầu vào inline và thanh tiến trình khi chạy nền.
- **Màn hình xem kết quả (tự động mở sau khi bấm `CHẠY PHÂN CÔNG (F5)`):**
  1. **Phân công theo bài báo:** Xem danh sách bài báo, chuyên gia được giao, điểm $S_{ij}$, tổng điểm và tìm kiếm (`Ctrl+F`, `Esc` để xóa lọc).
  2. **Thống kê tải chuyên gia:** Xem số bài giao $L_j$, giới hạn $C_j$ và tỷ lệ tải của từng chuyên gia.
  3. **Trực quan phân công:** Đồ thị hai phía ($P \to R$) kèm đường nét đứt đỏ `COI = 1` và biểu đồ cột tải chuyên gia ($L_j$ vs $C_j$).
  4. **Đối chiếu kết quả thực tế:** So sánh phương án phân công của thuật toán với phân công thực tế trên Hugging Face (`Hit@K`, `Precision`, `Recall`, `F1`).
  5. **Xem CSDL:** Duyệt trực tiếp các bảng trong `Final/conference_dss.db` có lọc và phân trang.
- Hỗ trợ xuất kết quả `.csv`, xem chi tiết từng dòng bằng click hoặc phím `Enter`/`Space`, và quay lại màn hình nhập liệu bất kỳ lúc nào.

---

## 5. Cấu trúc thư mục

```text
├── Final/                              # Phiên bản chính (dữ liệu thực tế Hugging Face)
│   ├── app.py                          # Giao diện Tkinter/ttk (Màn hình nhập & 5 tab kết quả)
│   ├── solvers.py                      # Bộ giải ILP/LP (HiGHS), GA + Local Search & đối chiếu HF
│   ├── db_setup.py                     # Tải dữ liệu HF, tính TF-IDF cosine, COI & quản lý SQLite
│   ├── conference_dss.db               # CSDL SQLite đã tiền xử lý cho SWJ & F1000
│   ├── hf_cache/                       # Bộ đệm JSON từ Hugging Face
│   └── requirements.txt                # Thư viện Python cần thiết (numpy, scipy)
├── gialap/                             # Phiên bản giả lập ban đầu (500 bài báo mẫu, Jaccard)
├── .claude/skills/senior-frontend/     # Skill hướng dẫn thiết kế & kiểm thử giao diện
└── README.md
```

---

## 6. Hướng dẫn cài đặt và chạy

Yêu cầu Python 3.10+ (đã kiểm thử trên Python 3.14).

```bash
# 1. Di chuyển vào thư mục Final
cd Final

# 2. Cài đặt thư viện phụ thuộc
pip install -r requirements.txt

# 3. Khởi chạy giao diện ứng dụng
python app.py
```

*(Tùy chọn: nếu muốn tái tạo lại CSDL từ `hf_cache/` hoặc Hugging Face API, chạy `python db_setup.py` trong thư mục `Final/`.)*
