# Demo I-JEPA trên CIFAR-10 và Imagenette

So sánh I-JEPA (dùng [repo chính thức](https://github.com/facebookresearch/ijepa)) với MAE, supervised và encoder khởi tạo ngẫu nhiên.

## 1. Clone

Thư mục `ijepa/` là git submodule, nên cần thêm `--recurse-submodules`:

```bash
git clone --recurse-submodules git@github.com:phamnhatkhoa2506/demo_ijepa.git
cd demo_ijepa
```

Chưa cài SSH key thì dùng `https://github.com/phamnhatkhoa2506/demo_ijepa.git`.

Nếu đã clone mà `ijepa/` bị trống:

```bash
git submodule update --init
```

## 2. Xem demo tổng hợp (không cần GPU)

Notebook `demo/demo_ijepa.ipynb` đã chạy sẵn, mở ra là xem được. Để chạy lại:

```bash
pip install jupyterlab numpy pandas matplotlib
cd demo
jupyter lab demo_ijepa.ipynb
```

Notebook chỉ đọc kết quả trong `demo/data/` và `demo/figures/`, không train lại.

## 3. Train lại trên Kaggle (cần GPU)

Cần tài khoản Kaggle dùng được GPU và Internet, cùng Kaggle CLI đã đăng nhập (`pip install kaggle`).

1. Trong `notebooks/<tên>/kernel-metadata.json`, đổi `pnk123456` thành username Kaggle của bạn (cả `id` và `kernel_sources`).
2. Chạy (ví dụ với notebook 01):

```bash
kaggle kernels push -p notebooks/01_cifar10
kaggle kernels status <username>/ijepa-01-cifar10
kaggle kernels output <username>/ijepa-01-cifar10 -p results/01_cifar10
```

| Notebook | Nội dung | Thời gian (2× T4) |
|---|---|---|
| `01_cifar10` | I-JEPA, MAE, supervised, random | ~3 giờ 43 |
| `02_cifar10_targets` | Thay đổi số target block | ~2 giờ 50 |
| `03_cifar10_analysis` | Phân tích embedding (chạy sau 01 và 02) | ~1 giờ 17 |
| `04_imagenette` | Imagenette 128px | ~2 giờ |
| `05_imagenette_long` | Train dài hơn, 2 seed | ~4 giờ 25 |
| `06_imagenette_patch8` | Lưới mịn hơn (patch 8) | xem lưu ý |

**Lưu ý:** ở notebook 06, I-JEPA bị hết bộ nhớ GPU (CUDA OOM) với batch 128. Chỉ phần MAE chạy xong.

Nếu sửa code trong `jepa_demo/` hoặc `configs/`, hãy tạo lại notebook trước khi push, ví dụ `python notebooks/01_cifar10/build_nb.py`.

## Cấu trúc

| Thư mục | Nội dung |
|---|---|
| `ijepa/` | Repo I-JEPA gốc, không sửa (commit `52c1ae9`) |
| `jepa_demo/` | MAE, supervised, đánh giá, vẽ hình, launcher |
| `configs/` | Cấu hình I-JEPA |
| `notebooks/` | Notebook Kaggle và script tạo chúng |
| `results/` | Kết quả đã tải về (không gồm checkpoint) |
| `demo/` | Notebook tổng hợp |

Repo I-JEPA dùng giấy phép riêng, xem `ijepa/LICENSE`.
