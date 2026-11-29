"""Build 05_imagenette_long.ipynb: longer pretraining (200 epochs) x 2 seeds for I-JEPA and MAE.

Random-init / supervised / 100-epoch numbers are NOT retrained: embedded from
results/04_imagenette/outputs/results.json (notebook 04).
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
# Imagenette: pretrain lâu hơn (200 epoch) và 2 seed

**Từ notebook 04 (100 epoch, 1 seed):** I-JEPA 64.3% vs MAE 67.7% (linear probe, 100% nhãn); kNN I-JEPA nhỉnh hơn
(56.2% vs 55.0%). Giữa epoch 49 và 100, I-JEPA vẫn tăng nhanh (linear 59.9% → 64.3%, kNN 49.7% → 56.2%) trong khi
MAE đã khá phẳng (66.3% → 67.7%).

**Giả thuyết:** I-JEPA chưa hội tụ ở 100 epoch nên pretrain lâu hơn sẽ thu hẹp (hoặc đảo) khoảng cách với MAE.
**Thí nghiệm:** I-JEPA và MAE, mỗi phương pháp **200 epoch × 2 seed** (0 và 1); mọi siêu tham số khác giữ nguyên.
4 tiến trình chạy đồng thời trên 2 GPU. Số liệu Random / Supervised / bản 100 epoch lấy từ notebook 04.

**Lưu ý về seed:** `train.py` của repo cố định seed 0 khi import. Launcher đặt lại seed sau khi import, nên seed khác
nhau đổi *khởi tạo mô hình* và *augmentation / vị trí mask*, nhưng thứ tự duyệt dữ liệu của sampler giữ nguyên.
Hai seed chỉ cho cảm nhận thô về độ dao động, chưa đủ để tính khoảng tin cậy.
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
EPOCHS, SEEDS = 200, (0, 1)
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
## 3. Pretrain: 2 I-JEPA + 2 MAE chạy đồng thời
I-JEPA chạy bằng `src.train.main` của repo qua `jepa_demo/launcher.py` (seed 0 → GPU 0, seed 1 → GPU 1); MAE bằng
`jepa_demo/run_mae.py` (cùng cách chia GPU). Mỗi GPU chia sẻ giữa một I-JEPA và một MAE. Ô này in tiến độ mỗi 5 phút.
""")
code(r"""
procs, dirs = {}, {}

def launch_jepa(seed):
    cfg = yaml.safe_load(open('configs/imagenette_vit_small.yaml', encoding='utf-8'))
    d = os.path.join(OUT, f'ijepa_s{seed}'); os.makedirs(d, exist_ok=True)
    cfg['data'].update(root_path=DATA, num_workers=2)
    cfg['logging']['folder'] = d
    cfg['optimization']['epochs'] = EPOCHS
    path = os.path.join(d, 'cfg.yaml'); yaml.safe_dump(cfg, open(path, 'w', encoding='utf-8'))
    log = open(os.path.join(d, 'train_stdout.log'), 'w')
    cmd = [sys.executable, os.path.abspath('jepa_demo/launcher.py'), REPO, path, str(seed % N_GPU), str(seed)]
    procs[f'I-JEPA s{seed}'] = subprocess.Popen(cmd, cwd=REPO, stdout=log, stderr=subprocess.STDOUT)
    dirs[f'I-JEPA s{seed}'] = (d, 'jepa_r0.csv')

def launch_mae(seed):
    d = os.path.join(OUT, f'mae_s{seed}'); os.makedirs(d, exist_ok=True)
    log = open(os.path.join(d, 'train_stdout.log'), 'w')
    cmd = [sys.executable, os.path.abspath('jepa_demo/run_mae.py'), REPO, NPZ, d, str(seed % N_GPU), str(seed), str(EPOCHS)]
    procs[f'MAE s{seed}'] = subprocess.Popen(cmd, cwd=os.getcwd(), stdout=log, stderr=subprocess.STDOUT)
    dirs[f'MAE s{seed}'] = (d, 'mae_r0.csv')

def progress():
    for n, (d, f) in dirs.items():
        p = os.path.join(d, f)
        try:
            r = pd.read_csv(p).iloc[-1]
            print(f"  [{n}] epoch {int(r['epoch'])}/{EPOCHS} loss {r['loss']:.4f}")
        except Exception:
            print(f'  [{n}] chưa có log')

t_start = time.time()
for s in SEEDS:
    launch_jepa(s); launch_mae(s)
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
## 4. Đánh giá encoder đóng băng
Mỗi run đánh giá hai checkpoint: **giữa lịch** (~epoch 100/200; lr cosine chưa giảm hết nên *không* tương đương bản 100 epoch
của notebook 04) và **cuối** (epoch 200). I-JEPA dùng target encoder (EMA). Linear probe 100% / 10% / 1% nhãn và kNN.
""")
code(r"""
dev = torch.device('cuda:0')
xtr_e, xte_e = to_gpu_tensor(xtr, dev), to_gpu_tensor(xte, dev)
ytr_e, yte_e = torch.as_tensor(ytr, device=dev), torch.as_tensor(yte, device=dev)
encs = {}
for s in SEEDS:
    for tag, fn in (('giữa', 'jepa-ep100.pth.tar'), ('cuối', 'jepa-latest.pth.tar')):
        p = f'{OUT}/ijepa_s{s}/{fn}'
        if os.path.exists(p):
            encs[('I-JEPA', s, tag)] = load_ijepa_encoder(p, 'vit_small', 128, 16)
    for tag, ep in (('giữa', EPOCHS // 2), ('cuối', EPOCHS)):
        p = f'{OUT}/mae_s{s}/mae-ep{ep}.pth.tar'
        if os.path.exists(p):
            enc = build_vit('vit_small', 128, 16); ck = torch.load(p, map_location='cpu', weights_only=False)
            enc.load_state_dict(ck['encoder']); encs[('MAE', s, tag)] = (enc, ck['epoch'])
print('checkpoint tìm thấy:', {k: v[1] for k, v in encs.items()})

results = {}
for key, (enc, ep) in encs.items():
    t0 = time.time()
    results[key], _ = evaluate_encoder(enc.to(dev), xtr_e, ytr_e, xte_e, yte_e, probe_steps=3000)
    enc.cpu(); print(key, f'(epoch {ep})', {a: round(b, 4) for a, b in results[key].items()}, f'{time.time() - t0:.0f}s')
with open(f'{OUT}/results.json', 'w', encoding='utf-8') as fh:
    json.dump({'|'.join(map(str, k)): v for k, v in results.items()}, fh, indent=2, ensure_ascii=False)
cols = ['linear_1', 'linear_0.1', 'linear_0.01', 'knn']
table = pd.DataFrame({k: v for k, v in results.items()}).T
table = (table[cols + ['feat_std']] * [100, 100, 100, 100, 1]).round(2)
table.columns = ['100% nhãn', '10% nhãn', '1% nhãn', 'kNN (k=20)', 'feat_std']
table.index.names = ['phương pháp', 'seed', 'checkpoint']
table
""")

md("""
## 5. So sánh với bản 100 epoch (notebook 04)
Trung bình 2 seed ở checkpoint cuối, đặt cạnh số liệu 100 epoch (1 seed) và các mốc Random / Supervised.
""")
code(r"""
BASE = json.loads(r'''""" + json.dumps(BASE, ensure_ascii=False) + r"""''')
def mean_metrics(method, tag='cuối'):
    rows = [v for (m, s, t), v in results.items() if m == method and t == tag]
    return ({k: float(np.mean([r[k] for r in rows])) for k in rows[0]}, len(rows)) if rows else (None, 0)
cmp = {'Random init (nb04)': BASE['Random init'], 'Supervised từ đầu (nb04)': BASE['Supervised (từ đầu)'],
       'MAE 100 ep (nb04)': BASE['MAE ep100'], 'I-JEPA 100 ep (nb04)': BASE['I-JEPA ep100']}
for m in ('MAE', 'I-JEPA'):
    mm, n = mean_metrics(m)
    if mm:
        cmp[f'{m} {EPOCHS} ep (TB {n} seed)'] = mm
viz.plot_accuracy_bars(cmp, ['linear_1', 'linear_0.1', 'linear_0.01', 'knn'],
                       ['100% nhãn', '10% nhãn', '1% nhãn', 'kNN'], path=f'{FIG}/accuracy.png',
                       title='Imagenette — pretrain 200 epoch (TB 2 seed) so với 100 epoch'); plt.show()
""")

md("## 6. Đường loss của hai seed")
code(r"""
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
for ax, (name, pat, ylab) in zip(axes, [('I-JEPA (SmoothL1 trên embedding)', 'ijepa_s{}/jepa_r0.csv', 'loss'),
                                        ('MAE (MSE trên pixel bị che)', 'mae_s{}/mae_r0.csv', 'loss')]):
    for s in SEEDS:
        p = os.path.join(OUT, pat.format(s))
        if os.path.exists(p):
            ax.plot(viz.epoch_loss(p), label=f'seed {s}', lw=2)
    ax.set_title(name); ax.set_xlabel('epoch'); ax.set_ylabel(ylab); ax.grid(alpha=.3); ax.legend()
fig.tight_layout(); fig.savefig(f'{FIG}/losses.png', dpi=130, bbox_inches='tight'); plt.show()
""")

md("## 7. Tổng kết tự động")
code(r"""
def seeds_str(method, c, tag='cuối'):
    v = [100 * r[c] for (m, s, t), r in sorted(results.items()) if m == method and t == tag]
    return f"{np.mean(v):.1f}% (seed: {', '.join(f'{x:.1f}' for x in v)})" if v else 'n/a'
lines = []
for c, lab in [('linear_1', '100% nhãn'), ('linear_0.1', '10% nhãn'), ('linear_0.01', '1% nhãn'), ('knn', 'kNN')]:
    lines.append(f"- {lab}: I-JEPA {EPOCHS}ep {seeds_str('I-JEPA', c)} | MAE {EPOCHS}ep {seeds_str('MAE', c)} "
                 f"| (nb04, 100ep: I-JEPA {100 * BASE['I-JEPA ep100'][c]:.1f}%, MAE {100 * BASE['MAE ep100'][c]:.1f}%)")
print('\n'.join(lines))
open(f'{OUT}/summary.txt', 'w', encoding='utf-8').write('\n'.join(lines))
""")
md("""
**Cách đọc:** so sánh chênh lệch I-JEPA − MAE ở 200 epoch với chênh lệch ở 100 epoch (notebook 04). Nếu I-JEPA tăng nhiều hơn
MAE khi train lâu hơn, giả thuyết "chưa hội tụ" được ủng hộ. Khi hai seed của cùng một phương pháp lệch nhau cỡ 1–2 điểm,
chênh lệch cùng cỡ giữa I-JEPA và MAE không đủ kết luận. Lưu ý thêm: ở mức 1% nhãn (~90 ảnh) kết quả còn phụ thuộc
vào tập con nhãn được chọn (cố định seed 0 trong `balanced_subset`), nên dao động rộng hơn các mức khác.
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={
    'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'},
    'language_info': {'name': 'python'}})
out = os.path.join(HERE, '05_imagenette_long.ipynb')
nbf.write(nb, out)
print('wrote', out, len(cells), 'cells')
