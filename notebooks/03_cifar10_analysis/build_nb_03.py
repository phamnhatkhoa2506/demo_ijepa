"""Build 03_cifar10_analysis.ipynb: evaluation-only analysis of the CIFAR-10 encoders.

No training: checkpoints come from the outputs of kernels 01 and 02 (kernel_sources).
"""
import os

import nbformat as nbf

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
EMBED = ['jepa_demo/__init__.py', 'jepa_demo/common.py', 'jepa_demo/evaluation.py',
         'jepa_demo/viz.py', 'jepa_demo/analysis.py']

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# Phân tích embedding của I-JEPA và MAE trên CIFAR-10

Ở notebook 01–02, t-SNE của I-JEPA / MAE trông gần giống encoder ngẫu nhiên dù linear probe đạt 57–66%
(Random: 32%). Notebook này **không train gì thêm**, chỉ phân tích lại các checkpoint đã có để hiểu vì sao:

1. **t-SNE công bằng hơn:** hàm vẽ cũ đưa feature thô vào t-SNE, trong khi linear probe chuẩn hoá từng chiều trước.
   Ta so sánh *feature thô* với *chuẩn hoá + PCA 50 chiều*, kèm điểm **silhouette** (đo độ tách cụm của nhãn thật).
2. **Ma trận nhầm lẫn và độ chính xác theo lớp:** encoder phân biệt tốt/kém lớp nào?
3. **Truy vấn kNN:** với một ảnh, các ảnh gần nhất trong không gian embedding có cùng lớp không? Kèm
   **precision@8** trên toàn bộ tập test.

Các mô hình: Random init, MAE (100 epoch), I-JEPA 4 target (notebook 01), I-JEPA 2 target (biến thể A, notebook 02).
*Supervised không có trong notebook này vì lần chạy trước không lưu checkpoint của nó.*
""")

md("## 1. Cài đặt")
code(r"""
import os, sys, glob, time, json, subprocess
import numpy as np, pandas as pd, torch
import matplotlib.pyplot as plt
import traceback

def _log_exc(shell, etype, value, tb, tb_offset=None):   # lưu traceback ra file để đọc lại qua CLI khi kernel lỗi
    with open(os.path.join('/kaggle/working' if os.path.isdir('/kaggle/working') else '.', 'error.txt'), 'a') as f:
        traceback.print_exception(etype, value, tb, file=f)
    shell.showtraceback((etype, value, tb), tb_offset=tb_offset)
get_ipython().set_custom_exc((Exception,), _log_exc)

ON_KAGGLE = os.path.isdir('/kaggle/working')
WORK = '/kaggle/working' if ON_KAGGLE else os.getcwd()
DATA = '/tmp/data' if ON_KAGGLE else os.path.join(WORK, 'data')
REPO = os.environ.get('IJEPA_REPO', '/tmp/ijepa')
COMMIT = '52c1ae95d05f743e000e8f10a1f3a79b10cff048'
OUT = os.path.join(WORK, 'outputs'); FIG = os.path.join(OUT, 'figures')
for d in (DATA, FIG, 'jepa_demo'):
    os.makedirs(d, exist_ok=True)
if not os.path.isdir(REPO):    # chỉ để lấy định nghĩa ViT gốc của repo
    subprocess.run(['git', 'clone', '-q', 'https://github.com/facebookresearch/ijepa.git', REPO], check=True)
    subprocess.run(['git', '-C', REPO, 'checkout', '-q', COMMIT], check=True)
dev = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
print('device:', dev)
""")
for rel in EMBED:
    with open(os.path.join(ROOT, rel), encoding='utf-8') as f:
        code(f'%%writefile {rel}\n' + f.read())
code(r"""
from jepa_demo.common import (add_repo, seed_all, load_cifar10, to_gpu_tensor, build_vit,
                              load_ijepa_encoder, CIFAR10_CLASSES)
add_repo(REPO)
from jepa_demo.evaluation import extract_features
from jepa_demo import viz, analysis as an
seed_all(0)
""")

md("## 2. Nạp checkpoint từ output của kernel 01 và 02")
code(r"""
def find(pattern, must=None):
    hits = glob.glob(pattern, recursive=True)
    if must:
        hits = [p for p in hits if must in p.replace('\\', '/')]
    return sorted(hits)

CK = {'MAE': find('/kaggle/input/**/mae-ep100.pth.tar'),
      'I-JEPA 4 target': find('/kaggle/input/**/jepa-latest.pth.tar', '/ijepa/'),
      'I-JEPA 2 target (A)': find('/kaggle/input/**/jepa-latest.pth.tar', '/ijepa_A/')}
missing = [k for k, v in CK.items() if not v]
if missing:
    for root, dirs, files in os.walk('/kaggle/input'):
        print(root, files[:5])
    raise FileNotFoundError(f'Không tìm thấy checkpoint cho {missing}; xem cấu trúc /kaggle/input ở trên')
CK = {k: v[0] for k, v in CK.items()}
print(json.dumps(CK, indent=1))

encs = {}
seed_all(0); encs['Random init'] = build_vit('vit_tiny', 32, 4)
e = build_vit('vit_tiny', 32, 4)
e.load_state_dict(torch.load(CK['MAE'], map_location='cpu', weights_only=False)['encoder']); encs['MAE'] = e
for k in ('I-JEPA 4 target', 'I-JEPA 2 target (A)'):
    encs[k], ep = load_ijepa_encoder(CK[k], 'vit_tiny', 32, 4)
    print(k, '— checkpoint ở epoch', ep)
""")

md("## 3. Trích xuất embedding (train 50 000 ảnh, test 10 000 ảnh)")
code(r"""
xtr, ytr, xte, yte = load_cifar10(DATA)
xtr_e, xte_e = to_gpu_tensor(xtr, dev), to_gpu_tensor(xte, dev)
ytr_e, yte_e = torch.as_tensor(ytr, device=dev), torch.as_tensor(yte, device=dev)
ftr, fte = {}, {}
for n, enc in encs.items():
    enc.to(dev)
    ftr[n], fte[n] = extract_features(enc, xtr_e), extract_features(enc, xte_e)
    enc.cpu()
print({n: tuple(f.shape) for n, f in fte.items()})
""")

md("""
## 4. t-SNE: feature thô vs chuẩn hoá + PCA
**Hàng trên** là cách vẽ cũ (feature thô). **Hàng dưới** chuẩn hoá từng chiều (z-score) rồi PCA xuống 50 chiều —
đúng cách linear probe nhìn dữ liệu. Nếu hàng dưới tách cụm rõ hơn thì hình cũ đã đánh giá thấp encoder.
""")
code(r"""
R = {n: an.prep_features(f, 'raw') for n, f in fte.items()}
P = {n: an.prep_features(f, 'std_pca') for n, f in fte.items()}
print('Feature thô'); viz.plot_tsne(R, yte, n=3000, path=f'{FIG}/tsne_raw.png'); plt.show()
""")
code(r"""
print('Chuẩn hoá + PCA 50'); viz.plot_tsne(P, yte, n=3000, path=f'{FIG}/tsne_std_pca.png'); plt.show()
""")
md("""
**Silhouette** (−1…1, cao hơn = các lớp tách biệt hơn trong không gian feature; tính trực tiếp trên feature, không
qua t-SNE nên không bị méo bởi phép chiếu 2D):
""")
code(r"""
sil = pd.DataFrame({n: {'feature thô': an.silhouette(R[n], yte), 'chuẩn hoá + PCA50': an.silhouette(P[n], yte)}
                    for n in encs}).T.round(3)
sil
""")

md("""
## 5. Ma trận nhầm lẫn và độ chính xác theo lớp (linear probe, 100% nhãn)
Cùng linear probe như notebook 01–02 (feature chuẩn hoá, AdamW 3000 bước), nhưng lấy dự đoán để xem lỗi nằm ở đâu.
""")
code(r"""
preds = {n: an.linear_probe_preds(ftr[n], ytr_e, fte[n]) for n in encs}
accs = {n: float((preds[n] == yte).mean()) for n in preds}
print({n: round(100 * a, 1) for n, a in accs.items()})
an.plot_confusions({k: preds[k] for k in ['MAE', 'I-JEPA 4 target', 'I-JEPA 2 target (A)']}, yte,
                   path=f'{FIG}/confusion.png'); plt.show()
""")
code(r"""
an.plot_per_class(preds, yte, path=f'{FIG}/per_class.png'); plt.show()
pd.DataFrame({n: 100 * an.per_class_accuracy(p, yte) for n, p in preds.items()},
             index=CIFAR10_CLASSES).round(1)
""")

md("""
## 6. Truy vấn kNN: ảnh gần nhất trong không gian embedding
**precision@8** = tỉ lệ trong 8 ảnh train gần nhất (cosine) cùng lớp với ảnh truy vấn, trung bình trên 10 000 ảnh test
(ngẫu nhiên ≈ 10%). Bên dưới là 6 truy vấn cố định cho mỗi mô hình: viền **xanh** = cùng lớp, **đỏ** = khác lớp.
""")
code(r"""
prec = {n: an.neighbor_precision(ftr[n], ytr_e, fte[n], yte_e, k=8) for n in encs}
print({n: f'{100 * p:.1f}%' for n, p in prec.items()})
queries = np.random.default_rng(3).choice(len(yte), 6, replace=False)
for n in ['Random init', 'MAE', 'I-JEPA 2 target (A)']:
    an.retrieval_figure(n, ftr[n], fte[n], ytr, yte, xtr, xte, queries, k=8,
                        path=f"{FIG}/retrieval_{n.split()[0]}{'_A' if '(A)' in n else ''}.png")
    plt.show()
""")

md("## 7. Tổng kết")
code(r"""
summary = pd.DataFrame({'linear probe (%)': {n: 100 * a for n, a in accs.items()},
                        'precision@8 (%)': {n: 100 * p for n, p in prec.items()},
                        'silhouette (std+PCA)': sil['chuẩn hoá + PCA50']}).round(2)
print(summary.to_string())
summary.to_csv(f'{OUT}/summary.csv')
sil.to_csv(f'{OUT}/silhouette.csv')
""")
md("""
**Cách đọc:**
- Nếu silhouette và t-SNE chuẩn hoá của I-JEPA/MAE cao hơn hẳn Random: hình cũ trông "như Random" chủ yếu do cách vẽ.
- Nếu vẫn thấp nhưng precision@8 và linear probe cao hơn Random nhiều: thông tin lớp có trong embedding nhưng nằm
  ở hướng tuyến tính chứ không thành cụm gọn — đặc trưng của self-supervised so với supervised (được train để tạo cụm).
- Ma trận nhầm lẫn cho biết các cặp lớp khó (mèo/chó, ô tô/xe tải…) — nên tập trung cải thiện ở đó.
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={
    'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'},
    'language_info': {'name': 'python'}})
out = os.path.join(HERE, '03_cifar10_analysis.ipynb')
nbf.write(nb, out)
print('wrote', out, len(cells), 'cells')
