"""Build 04_imagenette.ipynb: I-JEPA vs MAE vs supervised on Imagenette (128px, ViT-Small)."""
import os

import nbformat as nbf

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
EMBED = ['jepa_demo/__init__.py', 'jepa_demo/common.py', 'jepa_demo/mae.py',
         'jepa_demo/supervised.py', 'jepa_demo/evaluation.py', 'jepa_demo/viz.py',
         'jepa_demo/analysis.py', 'jepa_demo/launcher.py', 'jepa_demo/imagenette.py',
         'configs/imagenette_vit_small.yaml']

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# Demo I-JEPA trên Imagenette

**Imagenette** là tập con 10 lớp dễ phân biệt của ImageNet (tench, English springer, cassette player, chain saw, church,
French horn, garbage truck, gas pump, golf ball, parachute): khoảng 9 500 ảnh train và 3 900 ảnh val (dùng làm test),
ảnh thật to hơn và đa dạng hơn CIFAR-10. Ta dùng bản 160px, cắt giữa về **128×128**.

Pipeline giống notebook 01 (code gốc của [`facebookresearch/ijepa`](https://github.com/facebookresearch/ijepa),
commit `52c1ae9`, không sửa), với những thay đổi rút ra từ CIFAR-10:

| | CIFAR-10 (nb 01–02) | Imagenette (notebook này) |
|---|---|---|
| Ảnh / patch | 32px / 4 → lưới 8×8 | 128px / 16 → lưới **8×8** (cùng lưới) |
| Encoder | ViT-Tiny | **ViT-Small** (22M tham số) |
| Số target block | 4 (lần 1), **2 tốt nhất** | **2** |
| Epoch / batch | 100 / 256 | 100 / 128 (≈ 74 bước/epoch) |

Đối chứng: **MAE** (cùng ViT, cùng số epoch), **Random init**, **Supervised từ đầu** (100% / 10% / 1% nhãn).
Đánh giá trên encoder đóng băng: linear probe, kNN, t-SNE (chuẩn hoá + PCA), đường loss.

> Đây là lần chạy đầu trên Imagenette, siêu tham số **chưa được tinh chỉnh** (ví dụ lr, số epoch). Với chỉ ~9.5k ảnh,
> 100 epoch tương đương ~7 400 bước, ít hơn nhiều so với CIFAR-10 (~19 500 bước).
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
JEPA_DIR, MAE_DIR = os.path.join(OUT, 'ijepa'), os.path.join(OUT, 'mae')
for d in (DATA, FIG, JEPA_DIR, MAE_DIR, 'jepa_demo', 'configs'):
    os.makedirs(d, exist_ok=True)
if not os.path.isdir(REPO):
    subprocess.run(['git', 'clone', '-q', 'https://github.com/facebookresearch/ijepa.git', REPO], check=True)
    subprocess.run(['git', '-C', REPO, 'checkout', '-q', COMMIT], check=True)

N_GPU = torch.cuda.device_count()
assert N_GPU >= 1, 'Cần GPU (bật Accelerator trong Kaggle)'
# 2 GPU: I-JEPA (repo) trên GPU 0; MAE + supervised song song trên GPU 1
DEV_AUX = torch.device('cuda:1' if N_GPU >= 2 else 'cuda:0')
EPOCHS, BS = 100, 128
print('torch', torch.__version__, '| GPUs:', [torch.cuda.get_device_name(i) for i in range(N_GPU)])
""")
for rel in EMBED:
    with open(os.path.join(ROOT, rel), encoding='utf-8') as f:
        code(f'%%writefile {rel}\n' + f.read())
code(r"""
from jepa_demo.common import add_repo, seed_all, to_gpu_tensor, normalize, build_vit, load_ijepa_encoder
add_repo(REPO)
from jepa_demo.mae import train_mae
from jepa_demo.supervised import train_supervised
from jepa_demo.evaluation import evaluate_encoder, extract_features, balanced_subset
from jepa_demo import viz, analysis as an
from jepa_demo import imagenette as inet
from src.masks.multiblock import MaskCollator
seed_all(0)
""")

md("""
## 2. Dữ liệu Imagenette
Tải `imagenette2-160.tgz` (~100 MB). Bộ nạp của repo đọc trực tiếp thư mục `train/<lớp>/*.JPEG` (ImageFolder) và tự
làm RandomResizedCrop 128px; riêng MAE / supervised / đánh giá dùng mảng 128×128 đã cắt giữa, nạp sẵn lên GPU.
""")
code(r"""
t0 = time.time()
folder = inet.download(DATA)
xtr, ytr = inet.load_split(folder, 'train', 128)
xte, yte = inet.load_split(folder, 'val', 128)
print(f'train {xtr.shape}, test {xte.shape}, {np.bincount(ytr).tolist()} ảnh/lớp ({time.time() - t0:.0f}s)')
""")

md("""
## 3. Chiến lược che (multi-block masking)
Lưới 8×8 = 64 patch như ở CIFAR-10, 2 target block (15–20% diện tích) và 1 context block 85–100%; context bỏ mọi
patch thuộc target. Hình dùng đúng `MaskCollator` của repo.
""")
code(r"""
cfg = yaml.safe_load(open('configs/imagenette_vit_small.yaml', encoding='utf-8')); m = cfg['mask']
collator = MaskCollator(input_size=cfg['data']['crop_size'], patch_size=m['patch_size'],
                        enc_mask_scale=tuple(m['enc_mask_scale']), pred_mask_scale=tuple(m['pred_mask_scale']),
                        aspect_ratio=tuple(m['aspect_ratio']), nenc=m['num_enc_masks'],
                        npred=m['num_pred_masks'], allow_overlap=m['allow_overlap'], min_keep=m['min_keep'])
viz.plot_masks(collator, xte[:4], grid=cfg['data']['crop_size'] // m['patch_size'], path=f'{FIG}/masks.png'); plt.show()
""")

md("""
## 4. Pretrain I-JEPA bằng code gốc
ViT-Small (384 chiều, 12 block, 6 head), predictor 6 block, batch 128, AdamW lr 5e-4 (warmup 10 epoch, cosine),
EMA 0.996→1.0, weight-decay 0.04→0.4, fp32. Chạy `src.train.main` của repo qua `jepa_demo/launcher.py` (như notebook 02).
""")
code(r"""
cfg['data'].update(root_path=DATA)
cfg['logging']['folder'] = JEPA_DIR
cfg['optimization']['epochs'] = EPOCHS
CFG_PATH = os.path.join(JEPA_DIR, 'imagenette_vit_small.yaml')
yaml.safe_dump(cfg, open(CFG_PATH, 'w', encoding='utf-8'))
cmd = [sys.executable, os.path.abspath('jepa_demo/launcher.py'), REPO, CFG_PATH, '0']
jepa_log = open(os.path.join(JEPA_DIR, 'train_stdout.log'), 'w')
t_jepa = time.time()
jepa_proc = subprocess.Popen(cmd, cwd=REPO, stdout=jepa_log, stderr=subprocess.STDOUT)
print('I-JEPA đang chạy, PID', jepa_proc.pid)

def jepa_progress():
    p = os.path.join(JEPA_DIR, 'jepa_r0.csv')
    if os.path.exists(p) and os.path.getsize(p) > 60:
        r = pd.read_csv(p).iloc[-1]
        print(f"  [I-JEPA] epoch {int(r['epoch'])}/{EPOCHS} loss {r['loss']:.4f} "
              f"context {r['mask-A']:.0f} patch, target {r['mask-B']:.0f} patch/khối "
              f"({(time.time() - t_jepa) / 60:.0f} phút)")
if N_GPU < 2:
    while jepa_proc.poll() is None:
        time.sleep(300); jepa_progress()
""")

md("""
## 5. Baseline MAE (song song trên GPU thứ hai)
MAE dùng cùng ViT-Small của repo, che 75% patch và tái tạo pixel đã chuẩn hoá theo patch bằng decoder nhỏ (4 block, 128 chiều).
""")
code(r"""
xtr_t, xte_t = to_gpu_tensor(xtr, DEV_AUX), to_gpu_tensor(xte, DEV_AUX)
ytr_t, yte_t = torch.as_tensor(ytr, device=DEV_AUX), torch.as_tensor(yte, device=DEV_AUX)
t0 = time.time()
mae = train_mae(xtr_t, DEV_AUX, MAE_DIR, epochs=EPOCHS, batch_size=BS, lr=3e-4, warmup_epochs=10,
                ckpt_epochs=(EPOCHS // 2, EPOCHS), model_name='vit_small', patch_size=16)
print(f'MAE xong trong {(time.time() - t0) / 60:.0f} phút'); jepa_progress()
""")

md("""
## 6. Baseline supervised (từ đầu, có nhãn)
Cùng ViT-Small + một lớp linear, train end-to-end với 100%, 10% và 1% nhãn (tập con cân bằng lớp; 1% ≈ 90 ảnh).
""")
code(r"""
sup_acc, sup_models = {}, {}
ipe = len(xtr) // BS
for frac in (1.0, 0.1, 0.01):
    idx = torch.as_tensor(balanced_subset(ytr, frac), device=DEV_AUX)
    steps = (EPOCHS * ipe) if frac == 1.0 else 2000
    model, acc = train_supervised(xtr_t[idx], ytr_t[idx], xte_t, yte_t, DEV_AUX, steps=steps, batch_size=BS,
                                  lr=1e-3, model_name='vit_small', patch_size=16, tag=f'sup {frac:g}',
                                  print_every=max(1, steps // 5))
    sup_acc[f'linear_{frac:g}'] = acc; sup_models[frac] = model
print(sup_acc); jepa_progress()
""")

md("Chờ I-JEPA chạy xong (nếu còn đang chạy) và kiểm tra log của repo:")
code(r"""
while jepa_proc.poll() is None:
    time.sleep(300); jepa_progress()
rc = jepa_proc.returncode; jepa_log.close()
print(f'I-JEPA return code {rc}, tổng thời gian {(time.time() - t_jepa) / 60:.0f} phút')
print(''.join(open(os.path.join(JEPA_DIR, 'train_stdout.log')).readlines()[-6:]))
assert rc == 0, 'I-JEPA training failed — xem train_stdout.log'
""")

md("""
## 7. Đánh giá encoder đóng băng
Giống notebook 01: target encoder (EMA) cho I-JEPA, trung bình các token cuối, linear probe 100% / 10% / 1% nhãn và kNN;
`feat_std` gần 0 nghĩa là sụp đổ biểu diễn. Các checkpoint giữa chừng cho thấy xu hướng theo epoch
(`jepa-ep50` do repo lưu ở epoch 49).
""")
code(r"""
DEV_EVAL = torch.device('cuda:0')
xtr_e, xte_e = to_gpu_tensor(xtr, DEV_EVAL), to_gpu_tensor(xte, DEV_EVAL)
ytr_e, yte_e = torch.as_tensor(ytr, device=DEV_EVAL), torch.as_tensor(yte, device=DEV_EVAL)
NAME, PS = 'vit_small', 16
encoders = {}
seed_all(0); encoders['Random init'] = build_vit(NAME, 128, PS)
for p in sorted(glob.glob(f'{MAE_DIR}/mae-ep*.pth.tar'), key=lambda s: int(s.split('ep')[-1].split('.')[0])):
    enc = build_vit(NAME, 128, PS); ck = torch.load(p, map_location='cpu', weights_only=False)
    enc.load_state_dict(ck['encoder']); encoders[f"MAE ep{ck['epoch']}"] = enc
jepa_ckpts = {}
for p in glob.glob(f'{JEPA_DIR}/jepa-*.pth.tar'):
    enc, ep = load_ijepa_encoder(p, NAME, 128, PS); jepa_ckpts[ep] = enc
for ep in sorted(jepa_ckpts):
    encoders[f'I-JEPA ep{ep}'] = jepa_ckpts[ep]

results, test_feats = {}, {}
for name, enc in encoders.items():
    t0 = time.time()
    results[name], test_feats[name] = evaluate_encoder(enc.to(DEV_EVAL), xtr_e, ytr_e, xte_e, yte_e, probe_steps=3000)
    enc.cpu(); print(f'{name:16s} {results[name]}  ({time.time() - t0:.0f}s)')
results['Supervised (từ đầu)'] = dict(sup_acc)
test_feats['Supervised (từ đầu)'] = extract_features(sup_models[1.0].encoder.to(DEV_EVAL), xte_e)
with open(f'{OUT}/results.json', 'w', encoding='utf-8') as fh:
    json.dump(results, fh, indent=2, ensure_ascii=False)

cols = ['linear_1', 'linear_0.1', 'linear_0.01', 'knn']
table = pd.DataFrame(results).T.reindex(columns=cols + ['feat_std'])
table[cols] = (table[cols] * 100).round(2)
table.columns = ['100% nhãn', '10% nhãn', '1% nhãn', 'kNN (k=20)', 'feat_std']
table
""")
md("""
Với các mô hình self-supervised, cột "x% nhãn" là **linear probe trên encoder đóng băng**; với *Supervised* là
**train end-to-end từ đầu** trên đúng tập con đó.
""")
code(r"""
last_mae = [k for k in results if k.startswith('MAE')][-1]
last_jepa = [k for k in results if k.startswith('I-JEPA')][-1]
final = {'Random init': results['Random init'], last_mae: results[last_mae],
         last_jepa: results[last_jepa], 'Supervised (từ đầu)': results['Supervised (từ đầu)']}
viz.plot_accuracy_bars(final, ['linear_1', 'linear_0.1', 'linear_0.01'], ['100% nhãn', '10% nhãn', '1% nhãn'],
                       path=f'{FIG}/accuracy.png', title='Imagenette — độ chính xác theo lượng nhãn'); plt.show()
""")

md("""
## 8. t-SNE của embedding (tập test)
Dùng feature **chuẩn hoá + PCA 50 chiều** (rút kinh nghiệm từ notebook 03: feature thô làm t-SNE trông kém hơn thực tế).
Kèm điểm silhouette tính trực tiếp trên feature.
""")
code(r"""
sel = ['Random init', last_mae, last_jepa, 'Supervised (từ đầu)']
P = {k: an.prep_features(test_feats[k], 'std_pca') for k in sel}
viz.plot_tsne(P, yte, n=3000, classes=inet.CLASSES, path=f'{FIG}/tsne.png'); plt.show()
pd.Series({k: an.silhouette(P[k], yte) for k in sel}, name='silhouette (std+PCA50)').round(3)
""")

md("""
## 9. Đường loss khi pretrain
Loss I-JEPA đọc từ `jepa_r0.csv` do repo ghi. Hai loss không so sánh trực tiếp được (SmoothL1 trên embedding vs MSE
trên pixel), và loss I-JEPA thấp không đồng nghĩa biểu diễn tốt — phải xem kèm linear probe và `feat_std`.
""")
code(r"""
viz.plot_losses({'I-JEPA (SmoothL1 trên embedding)': (f'{JEPA_DIR}/jepa_r0.csv', 'loss'),
                 'MAE (MSE trên pixel bị che)': (f'{MAE_DIR}/mae_r0.csv', 'loss')},
                path=f'{FIG}/losses.png'); plt.show()
""")

md("## 10. MAE tái tạo pixel")
code(r"""
mae.eval(); torch.manual_seed(1)
x = normalize(xte_t[:8]); masked_in, recon = mae.reconstruct(x)
viz.plot_mae_recon(x, masked_in, recon, path=f'{FIG}/mae_recon.png', n=8); plt.show()
""")

md("## 11. Tổng kết tự động")
code(r"""
def pct(m, c): return 100 * results[m][c]
lines = []
for c, lab in [('linear_1', '100% nhãn'), ('linear_0.1', '10% nhãn'), ('linear_0.01', '1% nhãn')]:
    lines.append(f"- {lab}: I-JEPA {pct(last_jepa, c):.1f}% | MAE {pct(last_mae, c):.1f}% | "
                 f"Random {pct('Random init', c):.1f}% | Supervised từ đầu {pct('Supervised (từ đầu)', c):.1f}%")
lines.append(f"- kNN: I-JEPA {pct(last_jepa, 'knn'):.1f}% | MAE {pct(last_mae, 'knn'):.1f}% | "
             f"Random {pct('Random init', 'knn'):.1f}%")
print('\n'.join(lines))
open(f'{OUT}/summary.txt', 'w', encoding='utf-8').write('\n'.join(lines))
""")
md("""
**Giới hạn:** một lần chạy (1 seed), siêu tham số chưa tinh chỉnh, ~9.5k ảnh train và 100 epoch là rất ít cho ViT-Small
(22M tham số) — các con số tuyệt đối thấp hơn nhiều so với paper (ViT-H, ImageNet-1K, 300 epoch). Điều cần quan sát
là xu hướng so sánh giữa I-JEPA, MAE và supervised khi ít nhãn.
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={
    'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'},
    'language_info': {'name': 'python'}})
out = os.path.join(HERE, '04_imagenette.ipynb')
nbf.write(nb, out)
print('wrote', out, len(cells), 'cells')
