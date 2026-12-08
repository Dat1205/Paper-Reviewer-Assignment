# Hệ Trợ Giúp Quyết Định: Phân Công Phản Biện Bài Báo Khoa Học

Ứng dụng **Hệ trợ giúp quyết định (DSS)** hỗ trợ ban chương trình hội thảo khoa học phân công chuyên gia phản biện cho các bài báo khoa học, đi kèm cơ sở dữ liệu SQLite giả lập **500 bài báo**, hai phương pháp giải (**ILP/LP** và **GA + Tối ưu cục bộ**) và giao diện đồ họa **Tkinter**.

---

## 1. Mô hình toán học

Cho tập $n = 500$ bài báo $P = \{p_1, \dots, p_n\}$ và $m = 100$ chuyên gia phản biện $R = \{r_1, \dots, r_m\}$:

- **Độ phù hợp chuyên môn (Jaccard Similarity):** Mỗi bài báo $p_i$ có tập chủ đề $T(p_i)$ (1–3 chủ đề) và mỗi chuyên gia $r_j$ có tập lĩnh vực $T(r_j)$ (2–4 lĩnh vực):
  $$S_{ij} = \frac{|T(p_i) \cap T(r_j)|}{|T(p_i) \cup T(r_j)|}$$
- **Xung đột lợi ích ($\mathrm{COI}_{ij} \in \{0, 1\}$):** Sinh ngẫu nhiên (~10%) và lưu sẵn trong SQLite. Các cặp có $\mathrm{COI}_{ij} = 1$ được lọc bỏ trực tiếp ở mức truy vấn SQL trước khi giải.
- **Tham số do người dùng nhập:**
  - $K_1, K_2$: Số lượng phản biện tối thiểu và tối đa cho mỗi bài báo.
  - $C_j$: Năng lực tối đa (số bài nhiều nhất có thể nhận) của từng chuyên gia $r_j$.
- **Hàm mục tiêu & Ràng buộc:**
  $$\max Z = \sum_{i=1}^{n} \sum_{j=1}^{m} S_{ij} x_{ij}$$
  thỏa mãn:
  - $K_1 \le \sum_{j=1}^m x_{ij} \le K_2 \quad \forall i$
  - $\sum_{i=1}^n x_{ij} \le C_j \quad \forall j$
  - $x_{ij} = 0$ nếu $\mathrm{COI}_{ij} = 1$, và $x_{ij} \in \{0, 1\}$.

---

## 2. Hai phương pháp giải được cài đặt

1. **ILP/LP (`solve_ilp_lp`):**
   - Giải bài toán quy hoạch tuyến tính nới lỏng (LP relaxation) bằng bộ giải **HiGHS** (`scipy.optimize.linprog` trên ma trận thưa).
   - Do mô hình cơ bản có ma trận ràng buộc **unimodular hoàn toàn (TU)**, nghiệm LP tự nhiên nguyên $\{0, 1\}$ và cho nghiệm tối ưu toàn cục trong thời gian đa thức (tự động chuyển sang `scipy.optimize.milp` nếu phát hiện thành phần phân số).
2. **Giải thuật di truyền kết hợp Tối ưu cục bộ (`solve_ga_local_search`):**
   - Mã hóa cá thể theo từng bài báo từ danh sách chuyên gia hợp lệ ($\mathrm{COI}_{ij} = 0$), tự động thỏa mãn COI và định mức $[K_1, K_2]$.
   - Bổ sung **mục tiêu phụ cân bằng tải** với trọng số $\lambda$: $\text{Fitness} = \sum S_{ij} x_{ij} - \lambda \sum_j (L_j - \bar{L})^2 - M \sum_j \max(0, L_j - C_j)$.
   - Kết hợp **Local Search** gồm sửa quá tải (Repair) và hoán đổi cục bộ 1-1 để tinh chỉnh nghiệm.

---

## 3. Tính năng giao diện (`app.py`)

- **Thanh Menu (`Hệ thống`, `Thuật toán`, `Màn hình`, `Trợ giúp`):** Truy cập nhanh mọi chức năng và phím tắt `F5` để chạy phân công.
- **Chọn chế độ giải & Khung nhập dữ liệu riêng:** Chọn `ILP/LP` hoặc `GA + Tối ưu cục bộ` (kèm chỉnh `Quần thể`, `Thế hệ`, $\lambda$), nhập `K1`, `K2` và chỉnh sửa năng lực `C_j` cho từng chuyên gia.
- **4 Tab màn hình kết quả:**
  1. **Phân công theo bài báo:** Xem danh sách 500 bài báo, chủ đề, chuyên gia được giao, điểm $S_{ij}$ từng cặp, tổng điểm bài và tìm kiếm nhanh.
  2. **Thống kê tải chuyên gia:** Xem số bài được giao $L_j$, giới hạn $C_j$ và tỷ lệ tải của 100 chuyên gia.
  3. **Trực quan phân công:**
     - *Đồ thị hai phía ($P \to R$)* theo trang (10 bài/trang) hiển thị đường phân công kèm điểm $S_{ij}$ và tùy chọn hiển thị đường nét đứt đỏ `COI = 1`.
     - *Biểu đồ cột tải chuyên gia ($L_j$ vs $C_j$)* cho toàn bộ 100 chuyên gia.
  4. **Xem CSDL:** Duyệt trực tiếp 5 bảng trong `conference_dss.db` (`papers`, `reviewers`, `paper_reviewer_scores`, `run_history`, `assignments`) có tìm kiếm và phân trang.
- **Xuất CSV & Tạo lại CSDL:** Xuất kết quả phân công ra file `.csv` và hỗ trợ sinh lại bộ dữ liệu 500 mẫu mới.

---

## 4. Cấu trúc thư mục

```text
├── app.py                              # Giao diện Tkinter chính (Menu, 4 tab, trực quan hóa)
├── solvers.py                          # Bộ giải ILP/LP (HiGHS) và GA + Tối ưu cục bộ
├── db_setup.py                         # Khởi tạo SQLite, sinh 500 bài báo & tính Jaccard S_ij
├── conference_dss.db                   # CSDL SQLite mẫu (tự động tạo nếu chưa có)
├── Nhom7_Hệ_trợ_giúp_quyết_định.pdf    # Báo cáo bài tập lớn Nhóm 7
├── requirements.txt                    # Thư viện Python cần thiết
└── README.md
```

---

## 5. Hướng dẫn cài đặt và chạy

Yêu cầu Python 3.10+ (đã kiểm thử trên Python 3.14).

```bash
# 1. Cài đặt thư viện phụ thuộc
pip install -r requirements.txt

# 2. (Tùy chọn) Tạo mới CSDL 500 mẫu
python db_setup.py

# 3. Khởi chạy giao diện ứng dụng
python app.py
```
