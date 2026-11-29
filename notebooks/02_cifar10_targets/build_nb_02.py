"""Build 02_cifar10_targets.ipynb: I-JEPA on CIFAR-10 with fewer target blocks (bigger context).

Baselines (Random / MAE / Supervised / I-JEPA-4-targets) are NOT retrained: their numbers are
embedded from results/01_cifar10/outputs/results.json (run of notebook 01).
"""
import json
import os

import nbformat as nbf

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
EMBED = ['jepa_demo/__init__.py', 'jepa_demo/common.py', 'jepa_demo/evaluation.py',
         'jepa_demo/viz.py', 'jepa_demo/launcher.py', 'configs/cifar10_vit_tiny.yaml']

with open(os.path.join(ROOT, 'results', '01_cifar10', 'outputs', 'results.json'), encoding='utf-8') as f:
    PREV = json.load(f)
BASE = {'Random init': PREV['Random init'],
        'MAE (100 ep)': PREV['MAE ep100'],
        'I-JEPA 4 target (lần 1)': PREV['I-JEPA ep100'],
        'Supervised (từ đầu)': PREV['Supervised (từ đầu)']}

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# I-JEPA trên CIFAR-10 — ảnh hưởng của số target block

**Bối cảnh (notebook 01):** với cấu hình giống paper (4 target block), I-JEPA đạt 57.4% linear probe, *thấp hơn*
MAE (65.7%). Log của repo cho thấy encoder chỉ nhìn thấy khoảng **10.8 / 64 patch** làm context: trên lưới 8×8 của
CIFAR-10, 4 target block (15–20% diện tích mỗi khối) phủ gần hết vùng mà context được phép chiếm.

**Giả thuyết:** context quá nhỏ làm bài toán dự đoán của I-JEPA quá khó/thiếu thông tin ở quy mô nhỏ.
**Thí nghiệm:** giữ nguyên mọi thứ khác (ViT-Tiny, 100 epoch, lr, EMA, augmentation), chỉ đổi số target block:

| Biến thể | `num_pred_masks` | Dự kiến |
|---|---|---|
| (lần 1, đã chạy) | 4 | context ≈ 11 patch |
| **A** | 2 | context lớn hơn |
| **B** | 1 | context lớn nhất |

Hai biến thể chạy **song song trên 2 GPU** bằng code gốc của repo `facebookresearch/ijepa`
(commit `52c1ae9`, không sửa). Vì `main.py` của repo cố định cổng NCCL nên hai tiến trình sẽ tranh cổng;
ta dùng `jepa_demo/launcher.py` (khởi tạo nhóm gloo 1 tiến trình rồi gọi nguyên `src.train.main`).
Số liệu của MAE / Supervised / Random / I-JEPA 4 target lấy từ lần chạy trước, không train lại.
""")

md("## 1. Cài đặt")
code(r"""
import os, sys, json, time, subprocess
import yaml, numpy as np, pandas as pd, torch
import matplotlib.pyplot as plt

WORK = '/kaggle/working' if os.path.isdir('/kaggle/working') else os.getcwd()
DATA = '/tmp/data' if os.path.isdir('/kaggle/working') else os.path.join(WORK, 'data')
REPO = os.environ.get('IJEPA_REPO', '/tmp/ijepa')
COMMIT = '52c1ae95d05f743e000e8f10a1f3a79b10cff048'
OUT = os.path.join(WORK, 'outputs'); FIG = os.path.join(OUT, 'figures')
for d in (DATA, FIG, 'jepa_demo', 'configs'):
    os.makedirs(d, exist_ok=True)
if not os.path.isdir(REPO):
    subprocess.run(['git', 'clone', '-q', 'https://github.com/facebookresearch/ijepa.git', REPO], check=True)
    subprocess.run(['git', '-C', REPO, 'checkout', '-q', COMMIT], check=True)
N_GPU = torch.cuda.device_count()
EPOCHS = 100
print('torch', torch.__version__, '| GPUs:', [torch.cuda.get_device_name(i) for i in range(N_GPU)])
assert N_GPU >= 1, 'Cần GPU (bật Accelerator trong Kaggle)'
""")
for rel in EMBED:
    with open(os.path.join(ROOT, rel), encoding='utf-8') as f:
        code(f'%%writefile {rel}\n' + f.read())
code(r"""
from jepa_demo.common import (add_repo, seed_all, load_cifar10, export_imagefolder, to_gpu_tensor,
                              build_vit, load_ijepa_encoder)
add_repo(REPO)
from jepa_demo.evaluation import evaluate_encoder
from jepa_demo import viz
from src.masks.multiblock import MaskCollator
seed_all(0)
""")

md("## 2. Dữ liệu CIFAR-10 (xuất ra ImageFolder cho bộ nạp của repo)")
code(r"""
xtr, ytr, xte, yte = load_cifar10(DATA)
t0 = time.time()
export_imagefolder(xtr, ytr, os.path.join(DATA, 'cifar10_if', 'train'))
print(f'train {xtr.shape}, test {xte.shape} — xuất ImageFolder {time.time() - t0:.0f}s')
""")

md("""
## 3. Pretrain hai biến thể song song
Mỗi biến thể có thư mục log riêng. Ô này in tiến độ (epoch hiện tại, loss, kích thước context/target) mỗi 5 phút
để theo dõi trên trang Kaggle. Nếu chỉ có 1 GPU, hai biến thể chạy lần lượt.
""")
code(r"""
VARIANTS = {'A (2 target)': 2, 'B (1 target)': 1}
procs, dirs = {}, {}
def make_cfg(name, n_pred):
    cfg = yaml.safe_load(open('configs/cifar10_vit_tiny.yaml', encoding='utf-8'))
    d = os.path.join(OUT, 'ijepa_' + name.split()[0]); os.makedirs(d, exist_ok=True)
    cfg['data'].update(root_path=DATA, num_workers=2)
    cfg['logging']['folder'] = d
    cfg['mask']['num_pred_masks'] = n_pred
    cfg['optimization']['epochs'] = EPOCHS
    path = os.path.join(d, 'cfg.yaml'); yaml.safe_dump(cfg, open(path, 'w', encoding='utf-8'))
    return cfg, path, d

def launch(name, n_pred, gpu):
    cfg, path, d = make_cfg(name, n_pred); dirs[name] = d
    log = open(os.path.join(d, 'train_stdout.log'), 'w')
    cmd = [sys.executable, os.path.abspath('jepa_demo/launcher.py'), REPO, path, str(gpu)]
    procs[name] = subprocess.Popen(cmd, cwd=REPO, stdout=log, stderr=subprocess.STDOUT)
    print(f'[{name}] PID {procs[name].pid} trên GPU {gpu}: num_pred_masks={n_pred}')

def progress():
    for name, d in dirs.items():
        p = os.path.join(d, 'jepa_r0.csv')
        if os.path.exists(p) and os.path.getsize(p) > 60:
            r = pd.read_csv(p).iloc[-1]
            print(f"  [{name}] epoch {int(r['epoch'])}/{EPOCHS} loss {r['loss']:.4f} "
                  f"context {r['mask-A']:.0f} patch, target {r['mask-B']:.0f} patch/khối")

t_start = time.time()
names = list(VARIANTS)
if N_GPU >= 2:
    for g, n in enumerate(names):
        launch(n, VARIANTS[n], g)
else:
    for n in names:
        launch(n, VARIANTS[n], 0)
        procs[n].wait()
while any(p.poll() is None for p in procs.values()):
    time.sleep(300)
    print(f'--- {(time.time() - t_start) / 60:.0f} phút ---'); progress()
for n, p in procs.items():
    print(f'[{n}] return code {p.returncode}')
    if p.returncode != 0:
        print(''.join(open(os.path.join(dirs[n], 'train_stdout.log')).readlines()[-15:]))
print(f'Tổng thời gian pretrain: {(time.time() - t_start) / 60:.0f} phút')
""")

md("""
## 4. Context thực sự lớn bao nhiêu?
Kích thước context/target trung bình (số patch trên lưới 8×8 = 64) ghi bởi repo trong `jepa_r0.csv`.
Đây là kiểm tra trực tiếp giả thuyết ở đầu notebook.
""")
code(r"""
rows = {'I-JEPA 4 target (lần 1)': (10.8, 10.6)}
for n, d in dirs.items():
    c = pd.read_csv(os.path.join(d, 'jepa_r0.csv'))
    rows[n] = (c['mask-A'].mean(), c['mask-B'].mean())
pd.DataFrame(rows, index=['context (patch)', 'mỗi target (patch)']).T.round(1)
""")
code(r"""
cfg0 = yaml.safe_load(open('configs/cifar10_vit_tiny.yaml', encoding='utf-8')); m = cfg0['mask']
fig, axes = plt.subplots(len(VARIANTS), 1, figsize=(7.5, 3.2 * len(VARIANTS)))
for ax, (n, k) in zip(np.atleast_1d(axes), VARIANTS.items()):
    col = MaskCollator(input_size=32, patch_size=4, enc_mask_scale=tuple(m['enc_mask_scale']),
                       pred_mask_scale=tuple(m['pred_mask_scale']), aspect_ratio=tuple(m['aspect_ratio']),
                       nenc=1, npred=k, allow_overlap=False, min_keep=m['min_keep'])
    f = viz.plot_masks(col, xte[:2], grid=8); f.suptitle(n); f.savefig(f'{FIG}/masks_{n.split()[0]}.png', dpi=110)
    plt.close(f)
    ax.axis('off'); ax.imshow(plt.imread(f'{FIG}/masks_{n.split()[0]}.png'))
plt.tight_layout(); plt.show()
""")

md("""
## 5. Đánh giá encoder đóng băng
Giống notebook 01: target encoder (EMA), trung bình các token, linear probe 100% / 10% / 1% nhãn và kNN.
Các baseline lấy từ lần chạy trước (cùng giao thức đánh giá, cùng tập test).
""")
code(r"""
dev = torch.device('cuda:0')
xtr_e, xte_e = to_gpu_tensor(xtr, dev), to_gpu_tensor(xte, dev)
ytr_e, yte_e = torch.as_tensor(ytr, device=dev), torch.as_tensor(yte, device=dev)
BASE = json.loads(r'''""" + json.dumps(BASE, ensure_ascii=False) + r"""''')
results, feats = dict(BASE), {}
for n, d in dirs.items():
    ck = os.path.join(d, 'jepa-latest.pth.tar')
    if not os.path.exists(ck):
        print(f'[{n}] không có checkpoint — bỏ qua'); continue
    enc, ep = load_ijepa_encoder(ck, 'vit_tiny', 32, 4)
    t0 = time.time()
    r, f = evaluate_encoder(enc.to(dev), xtr_e, ytr_e, xte_e, yte_e, probe_steps=3000)
    name = f'I-JEPA {VARIANTS[n]} target ({n[0]})'
    results[name], feats[name] = r, f
    print(f'{name} (epoch {ep}): {r}  ({time.time() - t0:.0f}s)')
with open(f'{OUT}/results.json', 'w', encoding='utf-8') as fh:
    json.dump(results, fh, indent=2, ensure_ascii=False)
cols = ['linear_1', 'linear_0.1', 'linear_0.01', 'knn']
table = pd.DataFrame(results).T.reindex(columns=cols + ['feat_std'])
table[cols] = (table[cols] * 100).round(2)
table.columns = ['100% nhãn', '10% nhãn', '1% nhãn', 'kNN (k=20)', 'feat_std']
table
""")
code(r"""
viz.plot_accuracy_bars(results, ['linear_1', 'linear_0.1', 'linear_0.01'], ['100% nhãn', '10% nhãn', '1% nhãn'],
                       path=f'{FIG}/accuracy.png', title='CIFAR-10 — số target block và độ chính xác'); plt.show()
""")

md("## 6. Đường loss và t-SNE của các biến thể")
code(r"""
curves = {f'I-JEPA {n}': (os.path.join(d, 'jepa_r0.csv'), 'loss') for n, d in dirs.items()}
viz.plot_losses(curves, path=f'{FIG}/losses.png'); plt.show()
if feats:
    viz.plot_tsne(feats, yte, n=3000, path=f'{FIG}/tsne.png'); plt.show()
""")

md("## 7. Tổng kết tự động")
code(r"""
ij = [k for k in results if k.startswith('I-JEPA') and 'lần 1' not in k]
lines = []
for c, lab in [('linear_1', '100% nhãn'), ('linear_0.1', '10% nhãn'), ('linear_0.01', '1% nhãn'), ('knn', 'kNN')]:
    parts = [f"lần 1 (4 target) {100 * results['I-JEPA 4 target (lần 1)'][c]:.1f}%"]
    parts += [f"{k.replace('I-JEPA ', '')} {100 * results[k][c]:.1f}%" for k in ij]
    parts += [f"MAE {100 * results['MAE (100 ep)'][c]:.1f}%"]
    lines.append(f'- {lab}: ' + ' | '.join(parts))
print('\n'.join(lines))
open(f'{OUT}/summary.txt', 'w', encoding='utf-8').write('\n'.join(lines))
""")
md("""
**Cách đọc:** nếu context lớn hơn (A, B) làm I-JEPA tiến gần hoặc vượt MAE thì giả thuyết đúng: ở lưới 8×8 cấu hình
4 target của paper để lại quá ít context. Nếu không cải thiện, nguyên nhân nằm chỗ khác (kích thước mô hình, số
epoch, siêu tham số, độ phân giải patch) và cần thí nghiệm khác. Lưu ý mỗi cấu hình chỉ chạy 1 seed, nên các chênh
lệch vài phần trăm chưa đủ để kết luận chắc chắn.
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={
    'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'},
    'language_info': {'name': 'python'}})
out = os.path.join(HERE, '02_cifar10_targets.ipynb')
nbf.write(nb, out)
print('wrote', out, len(cells), 'cells')
