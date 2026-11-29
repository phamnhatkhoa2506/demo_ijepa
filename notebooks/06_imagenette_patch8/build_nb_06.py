"""Build 06_imagenette_patch8.ipynb: Imagenette 128px with patch 8 (16x16 grid).

Compares I-JEPA (2 and 4 target blocks) with MAE at the finer grid, against the patch-16 (8x8 grid)
numbers of notebook 04 (embedded from results/04_imagenette/outputs/results.json).
"""
import json
import os

import nbformat as nbf

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
EMBED = ['jepa_demo/__init__.py', 'jepa_demo/common.py', 'jepa_demo/mae.py', 'jepa_demo/evaluation.py',
         'jepa_demo/viz.py', 'jepa_demo/launcher.py', 'jepa_demo/run_mae.py', 'jepa_demo/imagenette.py',
         'configs/imagenette_vit_small.yaml']

with open(os.path.join(ROOT, 'results', '04_imagenette', 'outputs', 'results.json'), encoding='utf-8') as f:
    PREV = json.load(f)
BASE = {k: PREV[k] for k in ['Random init', 'MAE ep100', 'I-JEPA ep100', 'Supervised (từ đầu)']}

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# Imagenette: lưới patch mịn hơn (patch 8 → lưới 16×16)

**Bối cảnh:** ở lưới 8×8 (patch 16, notebook 04–05) MAE nhỉnh hơn I-JEPA khoảng 2–5 điểm linear probe và việc train lâu
hơn không thu hẹp khoảng cách. Hai nghi ngờ liên quan đến lưới: (1) mỗi target block chiếm ~3×3 patch, rất thô so với
vật thể, và có ảnh target rơi hết vào nền; (2) code gốc giới hạn khối context ≤ 7×7 và đặt ở góc trên-trái, nên với lưới
8×8 context luôn mất hàng/cột cuối (12,5% mỗi chiều), còn ở lưới 16×16 chỉ mất 6,25%.

**Thí nghiệm (kiểm soát):** ViT-Small, 128px, **100 epoch**, 1 seed, mọi siêu tham số như notebook 04; chỉ đổi
`patch_size` 16 → **8** (256 patch thay vì 64):

| Run | Mask | Mục đích |
|---|---|---|
| I-JEPA 2 target | như nb04 | đối chứng trực tiếp với nb04 (chỉ đổi lưới) |
| I-JEPA 4 target | **cấu hình của paper** | ở lưới mịn 4 target ít chiếm context hơn nhiều |
| MAE | che 75% patch | đối chứng, cùng lưới |

3 tiến trình chia 2 GPU. Random init (patch 8) được đánh giá lại; Supervised và bản patch 16 lấy từ notebook 04.
Chi phí tính toán gấp khoảng 4 lần notebook 04 (256 token/ảnh).
""")

md("## 1. Cài đặt")
code(r"""
import os, sys, json, glob, time, subprocess
import yaml, numpy as np, pandas as pd, torch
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
for d in (DATA, FIG, 'jepa_demo', 'configs'):
    os.makedirs(d, exist_ok=True)
if not os.path.isdir(REPO):
    subprocess.run(['git', 'clone', '-q', 'https://github.com/facebookresearch/ijepa.git', REPO], check=True)
    subprocess.run(['git', '-C', REPO, 'checkout', '-q', COMMIT], check=True)
N_GPU = torch.cuda.device_count()
assert N_GPU >= 1, 'Cần GPU (bật Accelerator trong Kaggle)'
EPOCHS, PATCH = 100, 8
print('torch', torch.__version__, '| GPUs:', [torch.cuda.get_device_name(i) for i in range(N_GPU)])
""")
for rel in EMBED:
    with open(os.path.join(ROOT, rel), encoding='utf-8') as f:
        code(f'%%writefile {rel}\n' + f.read())
code(r"""
from jepa_demo.common import add_repo, seed_all, to_gpu_tensor, build_vit, load_ijepa_encoder
add_repo(REPO)
from jepa_demo.evaluation import evaluate_encoder
from jepa_demo import viz
from jepa_demo import imagenette as inet
from src.masks.multiblock import MaskCollator
""")

md("## 2. Dữ liệu Imagenette (128×128, cắt giữa)")
code(r"""
t0 = time.time()
folder = inet.download(DATA)
xtr, ytr = inet.load_split(folder, 'train', 128)
xte, yte = inet.load_split(folder, 'val', 128)
NPZ = os.path.join(DATA, 'imagenette128_train.npz'); np.savez(NPZ, xtr=xtr)
print(f'train {xtr.shape}, test {xte.shape} ({time.time() - t0:.0f}s)')
""")

md("""
## 3. Mask trên lưới 16×16
Vẫn là `MaskCollator` gốc của repo, cùng tỉ lệ diện tích (target 15–20%, context 85–100%) nhưng tính trên 256 patch.
Hàng trên: 2 target; hàng dưới: 4 target.
""")
code(r"""
cfg0 = yaml.safe_load(open('configs/imagenette_vit_small.yaml', encoding='utf-8')); m = cfg0['mask']
ctx_stats = {}
for npred in (2, 4):
    col = MaskCollator(input_size=128, patch_size=PATCH, enc_mask_scale=tuple(m['enc_mask_scale']),
                       pred_mask_scale=tuple(m['pred_mask_scale']), aspect_ratio=tuple(m['aspect_ratio']),
                       nenc=1, npred=npred, allow_overlap=False, min_keep=m['min_keep'])
    f = viz.plot_masks(col, xte[:4], grid=128 // PATCH); f.suptitle(f'{npred} target block, lưới 16×16')
    f.savefig(f'{FIG}/masks_{npred}t.png', dpi=110); plt.show()
""")

md("""
## 4. Pretrain: 2 I-JEPA + 1 MAE đồng thời
- GPU 0: I-JEPA 2 target. GPU 1: I-JEPA 4 target **và** MAE (MAE nhẹ hơn nhiều).
- I-JEPA chạy bằng `src.train.main` của repo qua `jepa_demo/launcher.py`; MAE bằng `jepa_demo/run_mae.py`.
- Ô này in tiến độ mỗi 5 phút (kèm kích thước context/target trung bình của repo ghi trong CSV).
""")
code(r"""
procs, dirs = {}, {}

def launch_jepa(name, npred, gpu, seed=0):
    cfg = yaml.safe_load(open('configs/imagenette_vit_small.yaml', encoding='utf-8'))
    d = os.path.join(OUT, name); os.makedirs(d, exist_ok=True)
    cfg['data'].update(root_path=DATA, num_workers=2)
    cfg['logging']['folder'] = d
    cfg['optimization']['epochs'] = EPOCHS
    cfg['mask'].update(patch_size=PATCH, num_pred_masks=npred)
    path = os.path.join(d, 'cfg.yaml'); yaml.safe_dump(cfg, open(path, 'w', encoding='utf-8'))
    log = open(os.path.join(d, 'train_stdout.log'), 'w')
    cmd = [sys.executable, os.path.abspath('jepa_demo/launcher.py'), REPO, path, str(gpu % N_GPU), str(seed)]
    procs[name] = subprocess.Popen(cmd, cwd=REPO, stdout=log, stderr=subprocess.STDOUT)
    dirs[name] = (d, 'jepa_r0.csv')

def launch_mae(name, gpu, seed=0):
    d = os.path.join(OUT, name); os.makedirs(d, exist_ok=True)
    log = open(os.path.join(d, 'train_stdout.log'), 'w')
    cmd = [sys.executable, os.path.abspath('jepa_demo/run_mae.py'), REPO, NPZ, d, str(gpu % N_GPU), str(seed),
           str(EPOCHS), str(PATCH)]
    procs[name] = subprocess.Popen(cmd, cwd=os.getcwd(), stdout=log, stderr=subprocess.STDOUT)
    dirs[name] = (d, 'mae_r0.csv')

def progress():
    for n, (d, f) in dirs.items():
        try:
            r = pd.read_csv(os.path.join(d, f)).iloc[-1]
            extra = f" context {r['mask-A']:.0f}, target {r['mask-B']:.0f} patch/khối" if 'mask-A' in r else ''
            print(f"  [{n}] epoch {int(r['epoch'])}/{EPOCHS} loss {r['loss']:.4f}{extra}")
        except Exception:
            print(f'  [{n}] chưa có log')

t_start = time.time()
launch_jepa('ijepa_2t', 2, 0)
launch_jepa('ijepa_4t', 4, 1)
launch_mae('mae', 1)
print({n: p.pid for n, p in procs.items()})
while any(p.poll() is None for p in procs.values()):
    time.sleep(300)
    print(f'--- {(time.time() - t_start) / 60:.0f} phút, đang chạy: {[n for n, p in procs.items() if p.poll() is None]} ---')
    progress()
for n, p in procs.items():
    print(f'[{n}] return code {p.returncode}')
    if p.returncode != 0:
        print(''.join(open(os.path.join(dirs[n][0], 'train_stdout.log')).readlines()[-15:]))
print(f'Tổng thời gian pretrain: {(time.time() - t_start) / 60:.0f} phút')
""")

md("""
## 5. Kích thước context thực tế
Số patch context/target trung bình do repo ghi (lưới 16×16 = 256 patch). So với 8×8 (nb04): context ≈ 28/64 patch
(khoảng 44%).
""")
code(r"""
rows = {}
for n in ('ijepa_2t', 'ijepa_4t'):
    p = os.path.join(dirs[n][0], 'jepa_r0.csv')
    if os.path.exists(p):
        c = pd.read_csv(p); rows[n] = {'context (patch)': c['mask-A'].mean(), 'mỗi target (patch)': c['mask-B'].mean(),
                                       'context / 256 (%)': 100 * c['mask-A'].mean() / 256}
pd.DataFrame(rows).T.round(1)
""")

md("""
## 6. Đánh giá encoder đóng băng
Giống notebook 04: target encoder (EMA) cho I-JEPA, linear probe 100% / 10% / 1% nhãn và kNN. Checkpoint giữa lịch
(epoch ~50) và cuối (epoch 100). Random init (patch 8) được đánh giá lại vì kiến trúc khác nb04.
""")
code(r"""
dev = torch.device('cuda:0')
xtr_e, xte_e = to_gpu_tensor(xtr, dev), to_gpu_tensor(xte, dev)
ytr_e, yte_e = torch.as_tensor(ytr, device=dev), torch.as_tensor(yte, device=dev)
encs = {}
seed_all(0); encs['Random init (patch 8)'] = (build_vit('vit_small', 128, PATCH), 0)
for n, label in (('ijepa_2t', 'I-JEPA 2 target'), ('ijepa_4t', 'I-JEPA 4 target')):
    for tag, fn in (('giữa', 'jepa-ep50.pth.tar'), ('cuối', 'jepa-latest.pth.tar')):
        p = f'{OUT}/{n}/{fn}'
        if os.path.exists(p):
            encs[f'{label} ({tag})'] = load_ijepa_encoder(p, 'vit_small', 128, PATCH)
for tag, ep in (('giữa', EPOCHS // 2), ('cuối', EPOCHS)):
    p = f'{OUT}/mae/mae-ep{ep}.pth.tar'
    if os.path.exists(p):
        enc = build_vit('vit_small', 128, PATCH); ck = torch.load(p, map_location='cpu', weights_only=False)
        enc.load_state_dict(ck['encoder']); encs[f'MAE ({tag})'] = (enc, ck['epoch'])
print('checkpoint:', {k: v[1] for k, v in encs.items()})

results = {}
for name, (enc, ep) in encs.items():
    t0 = time.time()
    results[name], _ = evaluate_encoder(enc.to(dev), xtr_e, ytr_e, xte_e, yte_e, probe_steps=3000)
    enc.cpu(); print(f'{name:28s} (epoch {ep}) {({a: round(b, 4) for a, b in results[name].items()})}  {time.time() - t0:.0f}s')
with open(f'{OUT}/results.json', 'w', encoding='utf-8') as fh:
    json.dump(results, fh, indent=2, ensure_ascii=False)
cols = ['linear_1', 'linear_0.1', 'linear_0.01', 'knn']
table = pd.DataFrame(results).T[cols + ['feat_std']]
table[cols] = (table[cols] * 100).round(2); table['feat_std'] = table['feat_std'].round(3)
table.columns = ['100% nhãn', '10% nhãn', '1% nhãn', 'kNN (k=20)', 'feat_std']
table
""")

md("""
## 7. So sánh với lưới 8×8 (notebook 04, cùng 100 epoch, cùng seed 0)
""")
code(r"""
BASE = json.loads(r'''""" + json.dumps(BASE, ensure_ascii=False) + r"""''')
cmp = {'Random init (patch 16, nb04)': BASE['Random init'], 'Supervised (nb04)': BASE['Supervised (từ đầu)'],
       'MAE patch 16 (nb04)': BASE['MAE ep100'], 'I-JEPA 2 target patch 16 (nb04)': BASE['I-JEPA ep100']}
for k, v in [('Random init (patch 8)', 'Random init (patch 8)'), ('MAE patch 8', 'MAE (cuối)'),
             ('I-JEPA 2 target patch 8', 'I-JEPA 2 target (cuối)'), ('I-JEPA 4 target patch 8', 'I-JEPA 4 target (cuối)')]:
    if v in results:
        cmp[k] = results[v]
viz.plot_accuracy_bars(cmp, ['linear_1', 'linear_0.1', 'linear_0.01', 'knn'],
                       ['100% nhãn', '10% nhãn', '1% nhãn', 'kNN'], path=f'{FIG}/accuracy.png',
                       title='Imagenette — lưới 16×16 (patch 8) so với 8×8 (patch 16), 100 epoch'); plt.show()
""")

md("## 8. Đường loss")
code(r"""
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
for n in ('ijepa_2t', 'ijepa_4t'):
    p = os.path.join(OUT, n, 'jepa_r0.csv')
    if os.path.exists(p):
        axes[0].plot(viz.epoch_loss(p), label=n, lw=2)
axes[0].set_title('I-JEPA (SmoothL1 trên embedding)')
p = os.path.join(OUT, 'mae', 'mae_r0.csv')
if os.path.exists(p):
    axes[1].plot(viz.epoch_loss(p), lw=2)
axes[1].set_title('MAE (MSE trên pixel bị che)')
for ax in axes:
    ax.set_xlabel('epoch'); ax.set_ylabel('loss'); ax.grid(alpha=.3)
axes[0].legend(); fig.tight_layout(); fig.savefig(f'{FIG}/losses.png', dpi=130, bbox_inches='tight'); plt.show()
""")

md("## 9. Tổng kết tự động")
code(r"""
def pct(name, c): return f"{100 * results[name][c]:.1f}%" if name in results else 'n/a'
lines = []
for c, lab in [('linear_1', '100% nhãn'), ('linear_0.1', '10% nhãn'), ('linear_0.01', '1% nhãn'), ('knn', 'kNN')]:
    lines.append(f"- {lab}: patch 8 → I-JEPA 2t {pct('I-JEPA 2 target (cuối)', c)} | I-JEPA 4t {pct('I-JEPA 4 target (cuối)', c)} | "
                 f"MAE {pct('MAE (cuối)', c)} || patch 16 (nb04) → I-JEPA {100 * BASE['I-JEPA ep100'][c]:.1f}% | "
                 f"MAE {100 * BASE['MAE ep100'][c]:.1f}%")
print('\n'.join(lines))
open(f'{OUT}/summary.txt', 'w', encoding='utf-8').write('\n'.join(lines))
""")
md("""
**Cách đọc:** (1) lưới mịn có làm I-JEPA tăng nhiều hơn MAE không (so mức tăng từ patch 16 lên patch 8 của hai phương pháp);
(2) ở lưới mịn, 4 target (paper) có tốt hơn 2 target không; (3) khoảng cách I-JEPA − MAE có thu hẹp không.
Một seed và một lần chạy mỗi cấu hình, nên chênh lệch 1–2 điểm không đủ để kết luận. Cả ba run cùng 100 epoch; từ nb05 ta
biết 100 → 200 epoch còn tăng thêm khoảng 3–4 điểm cho cả hai phương pháp.
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={
    'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'},
    'language_info': {'name': 'python'}})
out = os.path.join(HERE, '06_imagenette_patch8.ipynb')
nbf.write(nb, out)
print('wrote', out, len(cells), 'cells')
