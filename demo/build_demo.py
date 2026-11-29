"""Build the self-contained summary demo: copies result files from ../results into ./data and ./figures,
then writes demo_ijepa.ipynb (reads only those local files; no training, no GPU)."""
import os
import shutil

import nbformat as nbf

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.abspath(os.path.join(HERE, '..', 'results'))

DATA = {  # dest in data/ : source under results/
    'c1_results.json': '01_cifar10/outputs/results.json',
    'c2_results.json': '02_cifar10_targets/outputs/results.json',
    'i4_results.json': '04_imagenette/outputs/results.json',
    'i5_results.json': '05_imagenette_long/outputs/results.json',
    'i6_results.json': '06_imagenette_patch8/outputs/results.json',
    'c1_ijepa.csv': '01_cifar10/outputs/ijepa/jepa_r0.csv',
    'c1_mae.csv': '01_cifar10/outputs/mae/mae_r0.csv',
    'c2_A.csv': '02_cifar10_targets/outputs/ijepa_A/jepa_r0.csv',
    'c2_B.csv': '02_cifar10_targets/outputs/ijepa_B/jepa_r0.csv',
    'i4_ijepa.csv': '04_imagenette/outputs/ijepa/jepa_r0.csv',
    'i4_mae.csv': '04_imagenette/outputs/mae/mae_r0.csv',
    'c3_summary.csv': '03_cifar10_analysis/outputs/summary.csv',
    'c3_silhouette.csv': '03_cifar10_analysis/outputs/silhouette.csv',
}
FIGS = {  # dest in figures/ : source under results/
    'i4_masks.png': '04_imagenette/outputs/figures/masks.png',
    'i4_mae_recon.png': '04_imagenette/outputs/figures/mae_recon.png',
    'i4_tsne.png': '04_imagenette/outputs/figures/tsne.png',
    'c1_mae_recon.png': '01_cifar10/outputs/figures/mae_recon.png',
    'c3_tsne_raw.png': '03_cifar10_analysis/outputs/figures/tsne_raw.png',
    'c3_tsne_std_pca.png': '03_cifar10_analysis/outputs/figures/tsne_std_pca.png',
    'c3_confusion.png': '03_cifar10_analysis/outputs/figures/confusion.png',
    'c3_per_class.png': '03_cifar10_analysis/outputs/figures/per_class.png',
    'c3_retrieval_I-JEPA_A.png': '03_cifar10_analysis/outputs/figures/retrieval_I-JEPA_A.png',
    'c3_retrieval_MAE.png': '03_cifar10_analysis/outputs/figures/retrieval_MAE.png',
    'c3_retrieval_Random.png': '03_cifar10_analysis/outputs/figures/retrieval_Random.png',
}
for sub, mapping in (('data', DATA), ('figures', FIGS)):
    os.makedirs(os.path.join(HERE, sub), exist_ok=True)
    for dest, src in mapping.items():
        s = os.path.join(RES, src)
        if not os.path.exists(s):
            raise FileNotFoundError(s)
        shutil.copyfile(s, os.path.join(HERE, sub, dest))
print('copied', len(DATA), 'data files and', len(FIGS), 'figures')

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

# ------------------------------------------------------------------------------------------ 0. intro
md(r"""
# I-JEPA và học tự giám sát (SSL): demo trên CIFAR-10 và Imagenette

Notebook này tổng hợp **kết quả thật** của dự án: chạy code chính thức [`facebookresearch/ijepa`](https://github.com/facebookresearch/ijepa)
(commit `52c1ae9`, không sửa) ở quy mô nhỏ, so với MAE, encoder khởi tạo ngẫu nhiên và huấn luyện có giám sát từ đầu.
Notebook **chỉ đọc kết quả đã có** (thư mục `data/` và `figures/` đi kèm), không train lại gì, chạy được trên laptop trong vài giây.

Mục tiêu của bản tổng hợp không chỉ là liệt kê số liệu mà là **chỉ ra điều gì có lợi và thú vị khi nói về SSL và JEPA**, đồng thời
**ghi lại những chỗ thất bại hoặc không như kỳ vọng, kèm lý do phỏng đoán và mức bằng chứng** của từng lý do.

### Cách đọc các nhãn

| Nhãn | Ý nghĩa |
|---|---|
| **[ĐIỂM SÁNG · SSL]** | kết quả có lợi cho học tự giám sát nói chung (MAE cũng hưởng) |
| **[ĐIỂM SÁNG · JEPA]** | kết quả đặc trưng cho I-JEPA, hoặc thú vị riêng với cách làm của JEPA |
| **[THẤT BẠI]** | kết quả không như kỳ vọng |
| **[PHỎNG ĐOÁN]** | lý do có thể giải thích một thất bại, kèm **Bằng chứng: có / một phần / chưa** |

> Quy ước trung thực: một "điểm sáng" của SSL nói chung **không** phải bằng chứng riêng cho JEPA, và mình ghi rõ khi nào là vậy.
""")

md(r"""
## 1. I-JEPA trong 2 phút

```
ảnh ──► [context block] ──► Context encoder (ViT) ──► Predictor ──► ẑ  (dự đoán embedding các target block)
   └──► [ảnh đầy đủ]    ──► Target encoder (EMA)   ──► h[target blocks] ─┘
                                      loss = SmoothL1(ẑ, LayerNorm(h))
```

- **Dự đoán trong không gian biểu diễn**, không tái tạo pixel (khác MAE) và không so sánh cặp ảnh dương/âm (khác contrastive).
- **Không cần decoder pixel, không cần negative, không cần augmentation thủ công mạnh**: trong thí nghiệm này chỉ dùng
  random-resized-crop và lật ngang (color jitter, blur đều tắt).
- Target encoder là **EMA** của context encoder, nên mục tiêu thay đổi chậm theo thời gian.
- **Multi-block masking:** vài target block (15–20% diện tích) và một context block lớn (85–100%) bỏ các patch thuộc target.

| Phương pháp | Mục tiêu học | Cần gì thêm |
|---|---|---|
| **I-JEPA** | dự đoán embedding của vùng bị che | target encoder EMA, predictor |
| **MAE** | tái tạo pixel của 75% patch bị che | decoder pixel |
| **Supervised** | phân loại 10 lớp | nhãn |
""")

md(r"""
## 2. Các thí nghiệm đã chạy

| Notebook | Dữ liệu / mô hình | Nội dung | Kết quả |
|---|---|---|---|
| 01 | CIFAR-10, ViT-Tiny, 100 epoch | I-JEPA (4 target) vs MAE vs Random vs Supervised | MAE hơn I-JEPA |
| 02 | CIFAR-10 | I-JEPA với 2 và 1 target block | 2 target tốt nhất |
| 03 | CIFAR-10 | phân tích embedding (t-SNE, nhầm lẫn, kNN) | cụm yếu nhưng có thông tin lớp |
| 04 | Imagenette 128px, ViT-Small, 100 epoch | I-JEPA (2 target) vs MAE vs Random vs Supervised | khoảng cách nhỏ hơn CIFAR |
| 05 | Imagenette | pretrain 200 epoch × 2 seed | MAE vẫn hơn |
| 06 | Imagenette, lưới 16×16 | MAE chạy xong; **I-JEPA hết bộ nhớ GPU** | I-JEPA ở lưới mịn chưa có kết quả |

Mọi đánh giá dùng **encoder đóng băng**: linear probe (100% / 10% / 1% nhãn, tập con cân bằng lớp) và kNN (k=20, cosine).
Với I-JEPA, encoder đánh giá là target encoder (EMA) như trong paper.
""")

# ------------------------------------------------------------------------------------------ setup code
code(r"""
import json
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from IPython.display import Image, display

plt.rcParams.update({'figure.dpi': 110, 'axes.grid': True, 'grid.alpha': .3,
                     'axes.spines.top': False, 'axes.spines.right': False})
D, F = 'data', 'figures'
jl = lambda n: json.load(open(f'{D}/{n}', encoding='utf-8'))
c1, c2, i4, i5, i6 = (jl(f'{p}_results.json') for p in ('c1', 'c2', 'i4', 'i5', 'i6'))
KEYS = ['linear_1', 'linear_0.1', 'linear_0.01', 'knn']
LAB = ['100% nhãn', '10% nhãn', '1% nhãn', 'kNN']

def mean5(method, tag='cuối'):                    # trung bình 2 seed của notebook 05
    rows = [v for k, v in i5.items() if k.startswith(method + '|') and k.endswith('|' + tag)]
    return {m: float(np.mean([r[m] for r in rows])) for m in rows[0]}

S = {   # setting -> method -> metrics (mỗi giá trị là tỉ lệ 0..1)
    'CIFAR-10\n(ViT-Tiny, 100 ep)': {
        'Random init': c1['Random init'], 'Supervised': c1['Supervised (từ đầu)'], 'MAE': c1['MAE ep100'],
        'I-JEPA 4 target': c1['I-JEPA ep100'], 'I-JEPA 2 target': c2['I-JEPA 2 target (A)']},
    'Imagenette\n(ViT-Small, 100 ep)': {
        'Random init': i4['Random init'], 'Supervised': i4['Supervised (từ đầu)'], 'MAE': i4['MAE ep100'],
        'I-JEPA 2 target': i4['I-JEPA ep100']},
    'Imagenette\n(200 ep, TB 2 seed)': {'MAE': mean5('MAE'), 'I-JEPA 2 target': mean5('I-JEPA')},
}
a, b, b2 = list(S.values())    # CIFAR-10 / Imagenette 100 ep / Imagenette 200 ep
COL = {'Random init': '#8c8c8c', 'Supervised': '#d62728', 'MAE': '#ff7f0e',
       'I-JEPA 4 target': '#1f77b4', 'I-JEPA 2 target': '#2ca02c'}
def eloss(path):
    d = pd.read_csv(path); d.columns = [c.strip() for c in d.columns]
    return d.groupby('epoch')['loss'].mean()
def show(name, w=950):
    display(Image(filename=f'{F}/{name}', width=w))
print('đã nạp:', {k: list(v) for k, v in S.items()})
""")

# ------------------------------------------------------------------------------------------ 3. scorecard
md(r"""
## 3. Bảng điểm: những luận điểm nào được ủng hộ và những luận điểm nào không

Đây là bản tóm tắt cả notebook; các phần sau đưa bằng chứng cho từng dòng.

| # | Luận điểm | Kết luận | Độ tin cậy | Ghi chú quan trọng |
|---|---|---|---|---|
| 1 | SSL học được biểu diễn hữu ích **không cần nhãn** | **Ủng hộ mạnh** | Cao | I-JEPA hơn encoder ngẫu nhiên 23–29 điểm trên cả hai tập, mọi cấu hình |
| 2 | Khi **ít nhãn**, SSL thắng train có giám sát từ đầu | **Ủng hộ** | Vừa | thắng ở 10% và 1% nhãn; baseline supervised khá yếu và chưa tinh chỉnh; MAE cũng thắng, thậm chí hơn |
| 3 | I-JEPA học được mà **không sụp đổ biểu diễn**, không negative, không decoder pixel | **Ủng hộ mạnh** | Cao | `feat_std` ổn định ở mọi run |
| 4 | **Thiết kế mask** quyết định chất lượng I-JEPA | **Ủng hộ** | Vừa | 2 target tốt hơn 4 (+3.5 điểm) và 1 (−1.5 so với 4); 1 seed, có nhiễu lẫn |
| 5 | Khoảng cách I-JEPA so với MAE **nhỏ hơn ở kNN** so với linear probe | Ủng hộ nhẹ | Thấp–vừa | đúng ở cả 3 cấu hình 2-target, nhưng chênh lệch nhỏ |
| 6 | I-JEPA **≥ MAE** ở quy mô nhỏ | **Không ủng hộ** | Cao | MAE hơn 1–9 điểm linear probe ở mọi cấu hình đã thử |
| 7 | "I-JEPA chưa hội tụ; train lâu hơn sẽ bắt kịp MAE" | **Bị bác bỏ** | Vừa–cao | 100 → 200 epoch: cả hai tăng ~3–4 điểm, khoảng cách không thu hẹp |
| 8 | Loss I-JEPA phản ánh chất lượng biểu diễn | **Không** | Cao | loss tăng sau đỉnh sớm trong khi kNN vẫn tăng |
| 9 | Embedding I-JEPA **tách cụm theo lớp** | **Không** (trừ vài lớp) | Cao | silhouette ≈ 0; thông tin lớp nằm ở hướng tuyến tính |
| 10 | Lưới patch mịn giúp | MAE: **có** (+4–5 điểm). I-JEPA: **chưa biết** | — | I-JEPA ở lưới 16×16 hết bộ nhớ GPU, chưa có kết quả |
""")

# ------------------------------------------------------------------------------------------ 4. SSL learns
md(r"""
## 4. [ĐIỂM SÁNG · SSL] Encoder học được nhiều từ ảnh không nhãn

Encoder ngẫu nhiên đã cho linear probe khá (32% trên CIFAR-10, 41% trên Imagenette, vì feature ngẫu nhiên vẫn giữ màu và kết cấu).
Pretrain không nhãn nâng con số này lên rất nhiều. **I-JEPA hơn Random 23–29 điểm** ở mọi cấu hình, và kNN (không train thêm gì) tăng tương tự.
""")
code(r"""
fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
methods = ['Random init', 'Supervised', 'MAE', 'I-JEPA 4 target', 'I-JEPA 2 target']
for ax, key, title in zip(axes, ['linear_1', 'knn'], ['Linear probe, 100% nhãn', 'kNN (k=20), không train thêm']):
    w = 0.16
    for j, m in enumerate(methods):
        vals = [100 * S[s][m][key] if (m in S[s] and key in S[s][m]) else np.nan for s in S]
        bars = ax.bar(np.arange(len(S)) + (j - 2) * w, vals, w, color=COL[m], label=m)
        ax.bar_label(bars, labels=['' if np.isnan(v) else f'{v:.1f}' for v in vals], fontsize=6.5, padding=1)
    ax.set_xticks(range(len(S)), list(S), fontsize=8); ax.set_title(title); ax.set_ylabel('Test accuracy (%)')
axes[0].set_ylim(0, 100); axes[0].legend(fontsize=7, loc='upper right', ncol=2)
fig.tight_layout(); plt.show()
gain = {'CIFAR-10 (I-JEPA 2 target)': S['CIFAR-10\n(ViT-Tiny, 100 ep)']['I-JEPA 2 target']['linear_1'] - S['CIFAR-10\n(ViT-Tiny, 100 ep)']['Random init']['linear_1'],
        'Imagenette 100 ep': S['Imagenette\n(ViT-Small, 100 ep)']['I-JEPA 2 target']['linear_1'] - S['Imagenette\n(ViT-Small, 100 ep)']['Random init']['linear_1'],
        'Imagenette 200 ep': S['Imagenette\n(200 ep, TB 2 seed)']['I-JEPA 2 target']['linear_1'] - S['Imagenette\n(ViT-Small, 100 ep)']['Random init']['linear_1']}
print('I-JEPA hơn Random (điểm %, linear probe 100% nhãn):', {k: round(100 * v, 1) for k, v in gain.items()})
""")
md(r"""
> **[Lưu ý]** Supervised ở 100% nhãn (84.0% trên CIFAR-10, 68.8% trên Imagenette) vẫn cao nhất ở CIFAR-10 (hơn MAE khoảng 18 điểm). Ở Imagenette nó chỉ hơn MAE 100 epoch khoảng 1 điểm
> và bị MAE 200 epoch vượt (71.1%), nhưng supervised không được train 200 epoch nên chưa so công bằng. Khi có đủ nhãn, học có giám sát vẫn là lựa chọn mạnh; giá trị của SSL nằm ở phần tiếp theo.
""")

# ------------------------------------------------------------------------------------------ 5. few labels
md(r"""
## 5. [ĐIỂM SÁNG · SSL] Khi nhãn khan hiếm, SSL thắng train từ đầu

Đây là lập luận kinh điển để dùng SSL: pretrain trên ảnh **không nhãn**, rồi chỉ cần rất ít nhãn để dùng. Đường nào nằm trên đường **Supervised** (đỏ) ở 10% và 1% nhãn
là phương pháp có lợi khi nhãn đắt.
""")
code(r"""
fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.2))
xs = [0, 1, 2]
def line(ax, d, lab, col, ls='-', mk='o'):
    ax.plot(xs, [100 * d[k] for k in KEYS[:3]], color=col, ls=ls, marker=mk, lw=2, label=lab)
a = S['CIFAR-10\n(ViT-Tiny, 100 ep)']
for m, mk in [('Random init', 'o'), ('Supervised', 's'), ('MAE', '^'), ('I-JEPA 4 target', 'D'), ('I-JEPA 2 target', 'D')]:
    line(axes[0], a[m], m, COL[m], mk=mk)
b, b2 = S['Imagenette\n(ViT-Small, 100 ep)'], S['Imagenette\n(200 ep, TB 2 seed)']
for m, mk in [('Random init', 'o'), ('Supervised', 's'), ('MAE', '^'), ('I-JEPA 2 target', 'D')]:
    line(axes[1], b[m], m + ' (100 ep)', COL[m], mk=mk)
line(axes[1], b2['MAE'], 'MAE (200 ep)', COL['MAE'], '--', 'x'); line(axes[1], b2['I-JEPA 2 target'], 'I-JEPA (200 ep)', COL['I-JEPA 2 target'], '--', 'x')
for ax, t in zip(axes, ['CIFAR-10', 'Imagenette']):
    ax.set_xticks(xs, ['100% nhãn', '10% nhãn', '1% nhãn']); ax.set_title(t); ax.set_ylabel('Test accuracy (%)'); ax.legend(fontsize=7)
fig.tight_layout(); plt.show()

rows = []
for s, ms in [('CIFAR-10', ['I-JEPA 4 target', 'I-JEPA 2 target', 'MAE']), ('Imagenette 100 ep', ['I-JEPA 2 target', 'MAE'])]:
    base = a if s == 'CIFAR-10' else b
    for m in ms:
        rows.append({'tập': s, 'phương pháp': m, **{f'{l} so với Supervised': round(100 * (base[m][k] - base['Supervised'][k]), 1)
                                                      for k, l in zip(KEYS[1:3], LAB[1:3])}})
for m in ('I-JEPA 2 target', 'MAE'):
    rows.append({'tập': 'Imagenette 200 ep (*)', 'phương pháp': m, **{f'{l} so với Supervised': round(100 * (b2[m][k] - b['Supervised'][k]), 1)
                                                                  for k, l in zip(KEYS[1:3], LAB[1:3])}})
pd.DataFrame(rows).set_index(['tập', 'phương pháp'])
""")
md(r"""
Bảng trên cho **chênh lệch điểm so với Supervised** (dương = SSL tốt hơn). (*) Dòng 200 epoch so với Supervised **100 epoch** (không train lại supervised ở 200 epoch), nên lợi thế bị đo hơi cao.

> **[ĐIỂM SÁNG · SSL]** I-JEPA (2 target) thắng supervised ở 10% và 1% nhãn trên cả hai tập: +4 đến +8 điểm ở 10% nhãn và +6 đến +8 điểm ở 1% nhãn. Cấu hình 4-target "yếu nhất" của CIFAR-10 chỉ hòa ở 10% nhãn (+0.6) nhưng vẫn thắng +5.2 điểm ở 1% nhãn.
>
> **[Lưu ý trung thực]** đây là lợi thế của **SSL nói chung**: MAE còn thắng supervised nhiều hơn I-JEPA (ví dụ CIFAR-10 1% nhãn: +12.6 so với +7.2). Baseline supervised là ViT học từ đầu với siêu tham số chưa tinh chỉnh trên ít dữ liệu,
> nên nó yếu hơn mức có thể đạt được (ví dụ với augmentation mạnh, tinh chỉnh) và lợi thế thực tế có thể nhỏ hơn. Ở mức 1% nhãn (~90–500 ảnh) kết quả còn phụ thuộc vào tập con nhãn đã chọn (cố định một tập).
""")

# ------------------------------------------------------------------------------------------ 6. no decoder
md(r"""
## 6. [ĐIỂM SÁNG · JEPA] Học được mà không cần vẽ lại pixel

**MAE** che 75% patch rồi dùng decoder **tái tạo pixel**. Hình dưới là đầu ra của MAE ở Imagenette: mờ, chia ô, nhưng đủ để encoder học đặc trưng.
**I-JEPA không có decoder và không có đầu ra nhìn được**: nó chỉ dự đoán embedding của vùng bị che, nên không tốn năng lực mô hình vào chi tiết pixel.
""")
code(r"""show('i4_mae_recon.png', 900)""")
md(r"""
Phần mask của I-JEPA (hàng dưới là cái encoder **thấy** và các target cần **dự đoán**), lấy bằng đúng `MaskCollator` của repo ở lưới 8×8 (ảnh 128px, patch 16):
""")
code(r"""show('i4_masks.png', 520)""")
md(r"""
> **[ĐIỂM SÁNG · JEPA]** I-JEPA học được biểu diễn tốt hơn nhiều so với ngẫu nhiên **mà không tái tạo pixel**, không so sánh cặp âm/dương, không augmentation màu.
> Đây là điểm cốt lõi của JEPA: dự đoán trừu tượng thay vì dự đoán chi tiết.
>
> **[Quan sát về mask]** mask được lấy **ngẫu nhiên, không phụ thuộc nội dung ảnh** (như paper). Ở ảnh đầu tiên cả hai target đều rơi vào nền, còn con cá nằm hết trong context. Xem phần 10 về hệ quả có thể có.

**Không sụp đổ biểu diễn.** Một rủi ro kinh điển của phương pháp không dùng negative là mọi ảnh cho cùng một embedding (collapse). `feat_std` là độ lệch chuẩn trung bình
của feature trên tập train (gần 0 nghĩa là sụp đổ):
""")
code(r"""
rows = {'CIFAR-10 Random init': c1['Random init'], 'CIFAR-10 MAE': c1['MAE ep100'], 'CIFAR-10 I-JEPA (4 target)': c1['I-JEPA ep100'],
        'CIFAR-10 I-JEPA (2 target)': c2['I-JEPA 2 target (A)'], 'CIFAR-10 I-JEPA (1 target)': c2['I-JEPA 1 target (B)'],
        'Imagenette Random init': i4['Random init'], 'Imagenette MAE': i4['MAE ep100'], 'Imagenette I-JEPA': i4['I-JEPA ep100'],
        'Imagenette I-JEPA 200 ep (s0)': i5['I-JEPA|0|cuối'], 'Imagenette I-JEPA 200 ep (s1)': i5['I-JEPA|1|cuối']}
pd.Series({k: round(v['feat_std'], 3) for k, v in rows.items()}, name='feat_std').to_frame()
""")
md(r"""
`feat_std` của I-JEPA ở mọi run nằm trong khoảng 0.27–0.33, cao hơn MAE (0.25–0.29) và xa 0: **không có dấu hiệu sụp đổ**.
Lưu ý `feat_std` chỉ để phát hiện sụp đổ, không đo chất lượng: encoder ngẫu nhiên ở Imagenette cũng có giá trị cao (0.345).
Cơ chế bảo vệ trong I-JEPA là target encoder EMA kết hợp với predictor; mình không tách riêng vai trò của từng thành phần ở đây (không có ablation tắt EMA).
""")

# ------------------------------------------------------------------------------------------ 7. mask design
md(r"""
## 7. [ĐIỂM SÁNG · JEPA] Thiết kế mask ảnh hưởng mạnh đến chất lượng

Ở lưới 8×8 của CIFAR-10, cấu hình mask của paper (4 target block) để lại cho encoder **chỉ khoảng 11 trong 64 patch** làm context
(đo trực tiếp từ log của repo). Mình thử giảm số target block để context lớn hơn, giữ nguyên mọi thứ khác (cùng 100 epoch, 1 seed).
""")
code(r"""
def ctx(csv):
    d = pd.read_csv(csv); d.columns = [c.strip() for c in d.columns]; return d['mask-A'].mean(), d['mask-B'].mean()
abl = {'4 target (như paper)': (ctx(f'{D}/c1_ijepa.csv'), c1['I-JEPA ep100']),
       '2 target': (ctx(f'{D}/c2_A.csv'), c2['I-JEPA 2 target (A)']),
       '1 target': (ctx(f'{D}/c2_B.csv'), c2['I-JEPA 1 target (B)'])}
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
for ax, key, t in zip(axes, ['linear_1', 'knn'], ['Linear probe, 100% nhãn', 'kNN']):
    vals = [100 * v[1][key] for v in abl.values()]
    bars = ax.bar(range(3), vals, color=['#1f77b4', '#2ca02c', '#9467bd'])
    ax.bar_label(bars, fmt='%.1f', padding=2); ax.set_title(t); ax.set_ylim(min(vals) - 6, max(vals) + 3)
    ax.set_xticks(range(3), [f'{k}\ncontext ≈ {v[0][0]:.0f}/64 patch' for k, v in abl.items()], fontsize=8)
fig.tight_layout(); plt.show()
pd.DataFrame({k: {'context (patch/64)': round(v[0][0], 1), 'mỗi target (patch)': round(v[0][1], 1),
                  'linear 100%': round(100 * v[1]['linear_1'], 1), 'kNN': round(100 * v[1]['knn'], 1)}
              for k, v in abl.items()}).T
""")
md(r"""
> **[ĐIỂM SÁNG · JEPA]** chỉ riêng việc đổi số target block từ 4 xuống 2 nâng I-JEPA thêm **3.5 điểm** linear probe và **4.7 điểm** kNN; không đổi gì ở mô hình hay dữ liệu.
> Đây là điểm thú vị về JEPA: **bài toán dự đoán (mask) tự nó là siêu tham số quan trọng**, không chỉ kiến trúc.

> **[THẤT BẠI một phần]** nhưng không phải cứ context lớn hơn là tốt: 1 target (context lớn nhất, khoảng 38/64 patch) lại **kém nhất**, thấp hơn cả 4 target.
>
> **[PHỎNG ĐOÁN] Bằng chứng: một phần.** Với 1 target, bài toán dự đoán quá dễ nên tín hiệu học yếu: loss của run 1-target xuống thấp hơn (0.013 so với 0.018 của 2-target ở điểm thấp nhất), nhưng loss thấp không có nghĩa biểu diễn tốt
> (xem phần 8). Số target đổi **đồng thời** hai thứ (kích thước context và lượng tín hiệu dự đoán trên mỗi ảnh), nên thí nghiệm này không tách riêng được hai tác động; ngoài ra mỗi cấu hình chỉ có 1 seed.
""")

# ------------------------------------------------------------------------------------------ 8. loss paradox
md(r"""
## 8. [ĐIỂM SÁNG · JEPA] Loss không phải thước đo chất lượng, và đó là bình thường

Với I-JEPA, mục tiêu (embedding của target encoder EMA) **thay đổi trong lúc train**. Hình dưới (CIFAR-10, 4 target): loss đạt đáy rất sớm rồi **tăng lên**,
trong khi chất lượng đo bằng kNN trên encoder đóng băng **vẫn tăng** giữa epoch 49 và 99.
""")
code(r"""
l = eloss(f'{D}/c1_ijepa.csv')
fig, ax = plt.subplots(figsize=(8, 3.8))
ax.plot(l.index, l.values, lw=2, color='#1f77b4', label='loss I-JEPA (trục trái)'); ax.set_xlabel('epoch'); ax.set_ylabel('SmoothL1')
ax2 = ax.twinx(); ax2.grid(False)
ep, kn = [49, 99], [100 * c1['I-JEPA ep49']['knn'], 100 * c1['I-JEPA ep99']['knn']]
ax2.plot(ep, kn, 'o-', color='#d62728', ms=9, lw=2, label='kNN (%) (trục phải)')
for e, k in zip(ep, kn):
    ax2.annotate(f'{k:.1f}%', (e, k), textcoords='offset points', xytext=(0, 9), ha='center', color='#d62728')
ax2.set_ylabel('kNN accuracy (%)'); ax2.set_ylim(40, 60)
h = ax.get_legend_handles_labels(); h2 = ax2.get_legend_handles_labels()
ax.legend(h[0] + h2[0], h[1] + h2[1], loc='lower right', fontsize=8)
print(f'loss thấp nhất {l.min():.3f} ở epoch {l.idxmin()}, cuối {l.iloc[-1]:.3f}')
fig.tight_layout(); plt.show()
""")
md(r"""
> **[ĐIỂM SÁNG · JEPA] / [Bài học thực hành]** không thể dùng loss để chọn mô hình hay biết đã train đủ chưa: phải đánh giá bằng linear probe hoặc kNN trên encoder đóng băng (rẻ và nhanh).
>
> **[PHỎNG ĐOÁN] Bằng chứng: một phần.** Loss tăng vì target encoder (EMA) dần mang nhiều thông tin hơn, tức là mục tiêu khó dần chứ không phải mô hình tệ đi. Bằng chứng gián tiếp là kNN tăng cùng lúc; mình chưa chạy đối chứng (ví dụ cố định target encoder) để xác nhận trực tiếp.
""")

# ------------------------------------------------------------------------------------------ 9. embeddings
md(r"""
## 9. Embedding trông như thế nào: kết quả hỗn hợp

Ở CIFAR-10, t-SNE của I-JEPA và MAE **không tạo ra cụm theo lớp** rõ ràng như mô hình Supervised (đúng như bạn nhận xét khi xem kết quả).
Mình đã kiểm tra liệu cách vẽ (feature thô) có phải nguyên nhân không, bằng cách chuẩn hoá từng chiều rồi PCA xuống 50 chiều trước khi chạy t-SNE:
""")
code(r"""
show('c3_tsne_std_pca.png', 1000)
sil = pd.read_csv(f'{D}/c3_silhouette.csv', index_col=0).round(3)
sil.columns = ['silhouette: feature thô', 'silhouette: chuẩn hoá + PCA50']
sil
""")
md(r"""
> **[THẤT BẠI] Bằng chứng: có.** Silhouette của mọi mô hình tự giám sát đều quanh 0 (từ −0.09 đến −0.01): **các lớp không thành cụm gọn**, và chuẩn hoá chỉ cải thiện chút ít
> (ví dụ Random từ −0.116 lên −0.093; MAE từ −0.037 lên −0.014). Vậy hình t-SNE "mờ" **không phải do cách vẽ**.
>
> **[PHỎNG ĐOÁN] Bằng chứng: một phần.** Biểu diễn tự giám sát giữ thông tin lớp ở **hướng tuyến tính** (linear probe 57–66% so với 32% của Random, và precision@8 gấp 2 lần Random) chứ không dồn thành cụm; học có giám sát thì được train **chính là để tạo cụm**
> nên không so sánh được trên tiêu chí này. Encoder nhỏ trên ảnh 32px có thể cũng chưa nén thông tin ngữ nghĩa đủ cao.

Các số đo định lượng cho thấy thông tin lớp **có** trong embedding: độ chính xác linear probe và precision@8 (tỉ lệ 8 ảnh gần nhất cùng lớp; ngẫu nhiên là 10%):
""")
code(r"""
s3 = pd.read_csv(f'{D}/c3_summary.csv', index_col=0).round(2)
s3.columns = ['linear probe (%)', 'precision@8 (%)', 'silhouette (chuẩn hoá+PCA50)']
s3
""")
md(r"""
Ảnh truy vấn kNN của I-JEPA (2 target): mỗi hàng là một ảnh test và 8 ảnh train gần nhất trong không gian embedding (viền xanh = cùng lớp, đỏ = khác lớp).
""")
code(r"""show('c3_retrieval_I-JEPA_A.png', 760)""")
md(r"""
> **[Quan sát, 6 truy vấn nên chỉ mang tính minh hoạ]** các ảnh gần nhất thường giống về **màu và nền** (mèo trên nền hồng/tím ra ếch trên nền tương tự; chó nâu ra cóc nâu; ngựa trên cỏ ra đà điểu và hươu trên cỏ),
> nhưng cũng có truy vấn đúng gần hết (hươu: 7/8 ảnh cùng lớp). Nghĩa là encoder này nắm cả ngữ nghĩa lẫn bối cảnh/màu sắc, mà chưa tách bạch hai thứ đó.
> Một số truy vấn có ảnh gần nhất trông gần như trùng với ảnh truy vấn, có thể do tập train và test của CIFAR-10 có ảnh gần trùng (mình chưa kiểm chứng), làm kNN cao hơn thực tế một chút.

**Ma trận nhầm lẫn** cho thấy mô hình sai ở đâu:
""")
code(r"""show('c3_confusion.png', 1000)""")
md(r"""
Lớp dễ: ếch, tàu, ô tô (67–78% tuỳ mô hình). Lớp khó: **mèo** (40–48%) và **chim** (42–51%). Cặp nhầm lẫn lớn nhất là **mèo ↔ chó** (~18–22% mỗi chiều), rồi **ô tô ↔ xe tải** và **máy bay ↔ tàu**
(12–17%): các cặp giống nhau về hình dạng hoặc bối cảnh, một lỗi "hợp lý" của mô hình chưa học được chi tiết phân biệt.

**Imagenette khá hơn CIFAR về mặt cụm:** ở t-SNE bên dưới, vài lớp (dù, bóng golf, máy cassette) tạo cụm tương đối rõ ở cả MAE và I-JEPA, nhưng phần lớn các lớp còn lại vẫn trộn.
""")
code(r"""show('i4_tsne.png', 1000)""")

# ------------------------------------------------------------------------------------------ 10. failure vs MAE
md(r"""
## 10. [THẤT BẠI] I-JEPA không vượt được MAE ở quy mô này

Đây là kết quả đáng chú ý nhất theo hướng "không như kỳ vọng". Paper I-JEPA báo cáo I-JEPA cạnh tranh hoặc vượt các phương pháp tái tạo như MAE ở **quy mô lớn** (ViT-H, ImageNet-1K);
mình không kiểm chứng lại con số của paper trong dự án này. Ở quy mô của mình, hiệu số I-JEPA − MAE (điểm %, âm = I-JEPA kém hơn):
""")
code(r"""
G = {'CIFAR-10\n4 target': (S['CIFAR-10\n(ViT-Tiny, 100 ep)']['I-JEPA 4 target'], S['CIFAR-10\n(ViT-Tiny, 100 ep)']['MAE']),
     'CIFAR-10\n2 target': (S['CIFAR-10\n(ViT-Tiny, 100 ep)']['I-JEPA 2 target'], S['CIFAR-10\n(ViT-Tiny, 100 ep)']['MAE']),
     'Imagenette\n100 ep': (b['I-JEPA 2 target'], b['MAE']),
     'Imagenette\n200 ep (TB 2 seed)': (b2['I-JEPA 2 target'], b2['MAE'])}
fig, ax = plt.subplots(figsize=(11, 4))
w = 0.2
for j, (k, l) in enumerate(zip(KEYS, LAB)):
    vals = [100 * (g[0][k] - g[1][k]) for g in G.values()]
    bb = ax.bar(np.arange(len(G)) + (j - 1.5) * w, vals, w, label=l)
    ax.bar_label(bb, fmt='%+.1f', fontsize=7, padding=1)
ax.axhline(0, color='k', lw=1); ax.set_xticks(range(len(G)), list(G), fontsize=8)
ax.set_ylabel('I-JEPA − MAE (điểm %)'); ax.legend(fontsize=8, ncol=4, loc='lower right'); ax.set_title('Dưới 0 = MAE tốt hơn')
fig.tight_layout(); plt.show()
sp = {m: [round(100 * i5[f'{m}|{s}|cuối']['linear_1'], 1) for s in (0, 1)] for m in ('I-JEPA', 'MAE')}
print('Linear probe 100% nhãn, 200 epoch, từng seed:', sp)
""")
md(r"""
**Quan sát chính:** MAE hơn ở linear probe ở **mọi** cấu hình (1–9 điểm; chênh lệch nhỏ nhất là 1.0 ở 1% nhãn Imagenette 100 epoch). Ở Imagenette 200 epoch, giá trị tệ nhất trong hai seed của MAE (70.8%) vẫn cao hơn giá trị tốt nhất của I-JEPA (69.0%).
Khoảng cách ở **kNN nhỏ hơn** ở cả ba cấu hình 2-target, và ở Imagenette 100 epoch I-JEPA còn nhỉnh hơn MAE (+1.2 điểm kNN), nhưng điều này **không bền**: sang 200 epoch MAE lại hơn (−1.7).

### Vì sao I-JEPA kém MAE ở đây? Các lý do phỏng đoán

| # | Phỏng đoán | Bằng chứng | Chi tiết |
|---|---|---|---|
| R1 | **Quy mô quá nhỏ** so với thiết lập mà paper báo cáo lợi thế (mô hình nhỏ, 9.5k–50k ảnh, 32–128px, 100–200 epoch) | chưa | Không tách riêng được trong dự án này; cần thử mô hình/dữ liệu lớn hơn để xác nhận. |
| R2 | **Lưới patch quá thô** (8×8): target ~3×3 patch rất lớn so với vật thể, context chỉ ~11–28/64 patch | một phần | Giảm số target (context lớn hơn) giúp +3.5 điểm. MAE tăng +4–5 điểm khi lưới mịn, nhưng **I-JEPA ở lưới mịn chưa chạy được (hết bộ nhớ GPU)**, nên chưa biết I-JEPA có hưởng lợi nhiều hơn MAE không. |
| R3 | **Mask ngẫu nhiên, không bám vật thể**: nhiều target rơi vào nền, tín hiệu dự đoán kém ngữ nghĩa | chưa | Quan sát được ở hình mask (cá ở context, hai target ở nền) nhưng chưa đo tác động. Còn một lệch hình học: code gốc giới hạn context ≤ 7×7 ở góc trên-trái, nên hàng/cột cuối không bao giờ là context. |
| R4 | **Siêu tham số chưa tinh chỉnh** (lr, EMA, độ sâu predictor, weight decay; 1 seed ở CIFAR) | chưa | Mọi siêu tham số lấy từ cấu hình ImageNet của repo, chỉ thu nhỏ. MAE cũng chưa tinh chỉnh nên không thiên vị rõ ràng, nhưng I-JEPA có nhiều siêu tham số nhạy hơn (EMA, mask). |
| R5 | **Mục tiêu pixel hữu ích ở độ phân giải thấp**: cạnh, màu, kết cấu đủ để phân biệt ảnh nhỏ, trong khi dự đoán trừu tượng cần nhiều dữ liệu hơn để học | chưa | Thuần phỏng đoán, phù hợp với việc MAE hưởng lợi nhiều khi lưới mịn hơn. |

Một giả thuyết đã được kiểm tra và **bị bác bỏ**:

> **[Bị bác bỏ] "I-JEPA chưa hội tụ; train lâu hơn sẽ bắt kịp MAE".** Ở 100 epoch, I-JEPA còn tăng nhanh (linear 59.9% → 64.3% giữa epoch 49 và 100) khiến giả thuyết này hấp dẫn. Nhưng khi gấp đôi lên 200 epoch (2 seed), cả hai đều tăng (~3–4 điểm ở 100% nhãn) mà **khoảng cách không thu hẹp** (−3.4 → −2.8 ở 100% nhãn,
> −2.4 → −2.6 ở 10%, và **rộng ra** ở 1% nhãn: −1.0 → −4.5). Hai seed của mỗi phương pháp lệch nhau chỉ 0.7–1.4 điểm, nhỏ hơn khoảng cách này.
> (Chú ý: số 1% nhãn dùng chung một tập con nhãn cố định nên dao động giữa các seed bị đánh giá thấp.)
""")

# ------------------------------------------------------------------------------------------ 11. finer grid
md(r"""
## 11. Lưới patch mịn hơn: một nửa câu trả lời

Để kiểm tra R2, mình chạy lại Imagenette với **patch 8** (lưới 16×16 = 256 patch) thay vì patch 16 (8×8), cùng ViT-Small, cùng 100 epoch.
""")
code(r"""
cmp = pd.DataFrame({
    'Random init, patch 16': i4['Random init'], 'Random init, patch 8': i6['Random init (patch 8)'],
    'MAE, patch 16': i4['MAE ep100'], 'MAE, patch 8': i6['MAE (cuối)']}).T[KEYS] * 100
cmp.columns = LAB
d = pd.DataFrame({'MAE: patch 8 − patch 16': cmp.loc['MAE, patch 8'] - cmp.loc['MAE, patch 16'],
                  'Random: patch 8 − patch 16': cmp.loc['Random init, patch 8'] - cmp.loc['Random init, patch 16']}).T
pd.concat([cmp, d]).round(1)
""")
md(r"""
> **[ĐIỂM SÁNG · SSL]** MAE tăng **+4.4 điểm** linear probe (67.7% → 72.1%) và +4.3 ở 10% nhãn khi lưới mịn hơn; mức tăng này **lớn hơn nhiều** mức tăng của encoder ngẫu nhiên (+1.9), nên là hiệu ứng thật của lưới, không chỉ do kiến trúc.
>
> **[THẤT BẠI, kỹ thuật]** cả hai run I-JEPA ở lưới mịn đều **hết bộ nhớ GPU ngay epoch 1** (fp32, batch 128, 256 token mỗi ảnh; run 2 target dùng hết ~14.4 GiB; xác nhận trong log của repo). Vì vậy **câu hỏi quan trọng nhất vẫn bỏ ngỏ:
> I-JEPA có hưởng lợi từ lưới mịn nhiều hơn MAE không?** Cách chạy lại: giảm batch xuống 64 (và giảm lr), ước tính ~6 giờ GPU mỗi run (chưa đo).
""")

# ------------------------------------------------------------------------------------------ 12. limits
md(r"""
## 12. Giới hạn cần nói trước khi trình bày

- **Số seed:** CIFAR-10 và Imagenette 100 epoch chỉ 1 seed; Imagenette 200 epoch có 2 seed nhưng chúng **không độc lập hoàn toàn**: `train.py` của repo cố định seed 0 khi import, ta đặt lại seed sau đó
  (đổi khởi tạo, augmentation và vị trí mask nhưng thứ tự duyệt dữ liệu của sampler giữ nguyên). Chênh lệch 1–2 điểm không đủ kết luận.
- **Quy mô nhỏ:** ViT-Tiny/Small, 9.5k–50k ảnh, 100–200 epoch: các con số tuyệt đối thấp hơn nhiều so với paper (ViT-H, ImageNet-1K, 300 epoch). Điều đáng xem là **xu hướng so sánh**, không phải con số.
- **Baseline supervised yếu và không tinh chỉnh**, nên lợi thế của SSL khi ít nhãn có thể bị đo cao.
- **Tập test:** Imagenette dùng tập `val` làm test; không có tập validation riêng để chọn siêu tham số (ta cũng không tinh chỉnh dựa trên nó).
- **1% nhãn** dùng một tập con cân bằng cố định (seed 0), nên dao động theo tập con không được phản ánh.
- **Lưới 16×16 cho I-JEPA chưa có kết quả** (hết bộ nhớ GPU), xem phần 11.
- Các lý do ở phần 10 là **phỏng đoán**; chỉ R2 có bằng chứng một phần.
""")

# ------------------------------------------------------------------------------------------ 13. conclusion
md(r"""
## 13. Kết luận

**Điều dự án này chứng minh được:**
1. Học tự giám sát hoạt động ngay cả ở quy mô rất nhỏ: I-JEPA hơn encoder ngẫu nhiên 23–29 điểm mà **không dùng nhãn, không decoder pixel, không negative**, và **không sụp đổ biểu diễn**.
2. Khi nhãn khan hiếm (10%, 1%), SSL (cả I-JEPA lẫn MAE) thắng train có giám sát từ đầu.
3. Với JEPA, **thiết kế bài toán dự đoán (mask)** tác động đáng kể, và **loss không phải thước đo chất lượng**: cần đánh giá bằng encoder đóng băng.

**Điều dự án này không chứng minh được:**
1. Rằng I-JEPA tốt hơn MAE: ở quy mô này MAE nhất quán nhỉnh hơn 1–9 điểm linear probe, dù khoảng cách nhỏ hơn ở kNN.
2. Rằng khoảng cách là do train chưa đủ lâu (đã bác bỏ), hay do lưới thô (chưa kiểm chứng được cho I-JEPA).

**Hướng tiếp theo, theo mức ưu tiên:**
1. Chạy I-JEPA ở lưới 16×16 (batch 64) để trả lời câu hỏi bỏ ngỏ ở phần 11.
2. Nhiều seed thật sự độc lập và tinh chỉnh siêu tham số (lr, EMA, predictor) cho cả I-JEPA và MAE.
3. Thử mask bám vật thể hoặc nhiều target nhỏ hơn để kiểm tra R3.
4. Tăng quy mô mô hình/dữ liệu để kiểm tra R1.
""")

md(r"""
## Phụ lục A. Toàn bộ số liệu (độ chính xác %, encoder đóng băng)
""")
code(r"""
rows = []
def add(setting, method, m):
    rows.append({'thiết lập': setting, 'phương pháp': method, **{l: round(100 * m[k], 1) if k in m else None for k, l in zip(KEYS, LAB)},
                 'feat_std': round(m['feat_std'], 3) if 'feat_std' in m else None})
for m, v in [('Random init', c1['Random init']), ('Supervised', c1['Supervised (từ đầu)']), ('MAE', c1['MAE ep100']),
             ('I-JEPA 4 target', c1['I-JEPA ep100']), ('I-JEPA 2 target', c2['I-JEPA 2 target (A)']), ('I-JEPA 1 target', c2['I-JEPA 1 target (B)'])]:
    add('CIFAR-10, ViT-Tiny, 100 ep', m, v)
for m, v in [('Random init', i4['Random init']), ('Supervised', i4['Supervised (từ đầu)']), ('MAE', i4['MAE ep100']), ('I-JEPA 2 target', i4['I-JEPA ep100'])]:
    add('Imagenette, ViT-Small, patch 16, 100 ep', m, v)
for k, v in sorted(i5.items()):
    if k.endswith('|cuối'):
        add('Imagenette, patch 16, 200 ep', f"{k.split('|')[0]} (seed {k.split('|')[1]})", v)
add('Imagenette, patch 8, 100 ep', 'Random init', i6['Random init (patch 8)']); add('Imagenette, patch 8, 100 ep', 'MAE', i6['MAE (cuối)'])
pd.DataFrame(rows).set_index(['thiết lập', 'phương pháp'])
""")
md(r"""
## Phụ lục B. Tái lập

- Code gốc: `https://github.com/facebookresearch/ijepa`, commit `52c1ae95d05f743e000e8f10a1f3a79b10cff048` (không sửa). Phần của dự án (MAE, supervised, đánh giá, launcher) nằm trong thư mục `jepa_demo/`.
- Chạy trên Kaggle (2× GPU T4, fp32). Notebook 01–06 nằm trong `notebooks/`, kết quả tải về trong `results/`. Thời gian thực tế: 01 ≈ 3 giờ 43, 02 ≈ 2 giờ 50, 03 ≈ 1 giờ 17, 04 ≈ 2 giờ, 05 ≈ 4 giờ 25,
  06 ≈ 11 giờ (phần lớn lãng phí sau khi hai run I-JEPA hết bộ nhớ GPU).
- Cấu hình I-JEPA chính: ViT-Tiny (CIFAR) hoặc ViT-Small (Imagenette), predictor 6 block, AdamW, EMA 0.996→1.0, weight-decay 0.04→0.4, fp32,
  augmentation chỉ gồm random-resized-crop (0.3–1) và lật ngang.
- Các số liệu và hình trong notebook này được sao chép nguyên văn từ kết quả các lần chạy trên; notebook không train lại gì.
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={
    'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'},
    'language_info': {'name': 'python'}})
out = os.path.join(HERE, 'demo_ijepa.ipynb')
nbf.write(nb, out)
print('wrote', out, len(cells), 'cells')
