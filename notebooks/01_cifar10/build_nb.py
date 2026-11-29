"""Build 01_cifar10.ipynb (self-contained: helper modules are embedded via %%writefile)."""
import os

import nbformat as nbf

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
EMBED = ['jepa_demo/__init__.py', 'jepa_demo/common.py', 'jepa_demo/mae.py',
         'jepa_demo/supervised.py', 'jepa_demo/evaluation.py', 'jepa_demo/viz.py',
         'jepa_demo/cpu_launcher.py', 'configs/cifar10_vit_tiny.yaml']

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# Demo I-JEPA trên CIFAR-10

**I-JEPA** (*Image-based Joint-Embedding Predictive Architecture*, Assran et al., CVPR 2023) là phương pháp
học tự giám sát (self-supervised): từ **một khối context** của ảnh, mô hình **dự đoán biểu diễn (embedding)**
của **các khối target** bị che, *không* dự đoán pixel và *không* cần augmentation tạo nhiều view.

```
ảnh ──► [context block] ──► Context encoder (ViT) ──► Predictor ──► ẑ  (dự đoán embedding các target)
   └──► [ảnh đầy đủ]    ──► Target encoder (EMA)   ──► h[target blocks] ─┘
                                        loss = SmoothL1(ẑ, LayerNorm(h))
```

Notebook này chạy **code chính thức** [`facebookresearch/ijepa`](https://github.com/facebookresearch/ijepa)
(cố định commit `52c1ae9`, không sửa dòng nào) với cấu hình thu nhỏ cho ảnh 32×32, rồi so sánh với:

| Mô hình | Cách học | Vai trò |
|---|---|---|
| **Random init** | không học | mốc dưới |
| **MAE** | che 75% patch, tái tạo **pixel** | đối chứng *generative* (cùng ViT, cùng số epoch) |
| **I-JEPA** | dự đoán **embedding** của target blocks | phương pháp chính |
| **Supervised** | train từ đầu có nhãn | mốc trên khi đủ nhãn |

Đánh giá trên **encoder đóng băng**: linear probe (100% / 10% / 1% nhãn) và kNN; kèm t-SNE và đường loss.
""")

md("## 1. Cài đặt môi trường")
code(r"""
import os, sys, json, glob, time, subprocess
import yaml, numpy as np, pandas as pd, torch
import matplotlib.pyplot as plt

SMOKE = os.environ.get('SMOKE') == '1'          # chạy thử nhanh trên CPU với dữ liệu giả
ON_KAGGLE = os.path.isdir('/kaggle/working')
WORK = '/kaggle/working' if ON_KAGGLE else os.getcwd()
DATA = '/tmp/data' if ON_KAGGLE else os.path.join(WORK, 'data')
REPO = os.environ.get('IJEPA_REPO', '/tmp/ijepa' if ON_KAGGLE else os.path.join(WORK, 'ijepa'))
COMMIT = '52c1ae95d05f743e000e8f10a1f3a79b10cff048'
OUT = os.path.join(WORK, 'outputs'); FIG = os.path.join(OUT, 'figures')
JEPA_DIR, MAE_DIR = os.path.join(OUT, 'ijepa'), os.path.join(OUT, 'mae')
for d in (DATA, FIG, JEPA_DIR, MAE_DIR, 'jepa_demo', 'configs'):
    os.makedirs(d, exist_ok=True)

if not os.path.isdir(REPO):
    subprocess.run(['git', 'clone', '-q', 'https://github.com/facebookresearch/ijepa.git', REPO], check=True)
    subprocess.run(['git', '-C', REPO, 'checkout', '-q', COMMIT], check=True)

N_GPU = torch.cuda.device_count()
# 2 GPU: I-JEPA (repo) chạy trên cuda:0, MAE + supervised chạy song song trên cuda:1
DEV_AUX = torch.device('cuda:1' if N_GPU >= 2 else ('cuda:0' if N_GPU else 'cpu'))
EPOCHS = 2 if SMOKE else 100
BS = 32 if SMOKE else 256
print('torch', torch.__version__, '| GPUs:', [torch.cuda.get_device_name(i) for i in range(N_GPU)],
      '| SMOKE' if SMOKE else '')
""")

md("Các module phụ trợ (đánh giá, MAE, supervised, vẽ hình) được ghi ra file để notebook tự chứa. "
   "Mô hình ViT trong cả ba phương pháp đều lấy từ `src/models/vision_transformer.py` của repo gốc.")
for rel in EMBED:
    with open(os.path.join(ROOT, rel), encoding='utf-8') as f:
        code(f'%%writefile {rel}\n' + f.read())

code(r"""
from jepa_demo.common import (add_repo, seed_all, load_cifar10, export_imagefolder, to_gpu_tensor,
                              normalize, build_vit, load_ijepa_encoder, CIFAR10_CLASSES)
add_repo(REPO)
from jepa_demo.mae import train_mae
from jepa_demo.supervised import train_supervised
from jepa_demo.evaluation import evaluate_encoder, extract_features, balanced_subset
from jepa_demo import viz
from src.masks.multiblock import MaskCollator   # mask generator gốc của I-JEPA
seed_all(0)
""")

md("""
## 2. Dữ liệu CIFAR-10
50 000 ảnh train / 10 000 ảnh test, 32×32, 10 lớp. Bộ nạp dữ liệu của repo chỉ đọc dạng `ImageFolder`,
nên ta xuất ảnh train ra `cifar10_if/train/<lớp>/*.png`. **I-JEPA không dùng nhãn** khi pretrain.
""")
code(r"""
xtr, ytr, xte, yte = load_cifar10(DATA, smoke=SMOKE)
t0 = time.time()
export_imagefolder(xtr, ytr, os.path.join(DATA, 'cifar10_if', 'train'))
print(f'train {xtr.shape}, test {xte.shape} — xuất ImageFolder trong {time.time() - t0:.0f}s')
""")

md("""
## 3. Chiến lược che (multi-block masking) của I-JEPA
Ảnh 32×32 với patch 4×4 → lưới **8×8 = 64 patch**. Mỗi ảnh lấy **4 target block** (15–20% diện tích, tỉ lệ
khung 0.75–1.5) và **1 context block** lớn (85–100%), sau đó **bỏ khỏi context mọi patch thuộc target**
để mô hình không thể "chép" đáp án. Hình dưới dùng đúng `MaskCollator` của repo.

> Lưu ý về code gốc: kích thước block bị giới hạn `< kích thước lưới`, nên context block tối đa 7×7 và luôn
> nằm ở góc trên-trái (hàng/cột cuối không bao giờ thuộc context). Với lưới 8×8 điều này rõ hơn ImageNet
> (14×14); ta giữ nguyên để trung thành với repo.
""")
code(r"""
cfg = yaml.safe_load(open('configs/cifar10_vit_tiny.yaml', encoding='utf-8'))
m = cfg['mask']
collator = MaskCollator(input_size=cfg['data']['crop_size'], patch_size=m['patch_size'],
                        enc_mask_scale=tuple(m['enc_mask_scale']), pred_mask_scale=tuple(m['pred_mask_scale']),
                        aspect_ratio=tuple(m['aspect_ratio']), nenc=m['num_enc_masks'],
                        npred=m['num_pred_masks'], allow_overlap=m['allow_overlap'], min_keep=m['min_keep'])
viz.plot_masks(collator, xte[:4], grid=cfg['data']['crop_size'] // m['patch_size'],
               path=f'{FIG}/masks.png'); plt.show()
""")

md("""
## 4. Pretrain I-JEPA bằng code gốc
Cấu hình (rút gọn từ `configs/in1k_vith14_ep300.yaml` của repo): ViT-Tiny (192 chiều, 12 block),
predictor 6 block, batch 256, AdamW lr 1e-3 (warmup 10 epoch, cosine), EMA 0.996→1.0, weight-decay 0.04→0.4,
fp32 (GPU T4 không hỗ trợ bf16). Chạy bằng chính lệnh của repo: `python main.py --fname <cfg> --devices cuda:0`.
""")
code(r"""
cfg['data']['root_path'] = DATA
cfg['logging']['folder'] = JEPA_DIR
cfg['optimization']['epochs'] = EPOCHS
if SMOKE:
    cfg['data'].update(batch_size=BS, num_workers=0)
    cfg['optimization']['warmup'] = 1
if not N_GPU:
    cfg['data']['pin_mem'] = False
CFG_PATH = os.path.join(JEPA_DIR, 'cifar10_vit_tiny.yaml')
yaml.safe_dump(cfg, open(CFG_PATH, 'w'))

if N_GPU:
    cmd = [sys.executable, 'main.py', '--fname', CFG_PATH, '--devices', 'cuda:0']
else:  # CPU smoke test: khởi tạo gloo rồi gọi nguyên src.train.main của repo
    cmd = [sys.executable, os.path.abspath('jepa_demo/cpu_launcher.py'), REPO, CFG_PATH]
jepa_log = open(os.path.join(JEPA_DIR, 'train_stdout.log'), 'w')
t_jepa = time.time()
jepa_proc = subprocess.Popen(cmd, cwd=REPO, stdout=jepa_log, stderr=subprocess.STDOUT)
print('I-JEPA đang chạy, PID', jepa_proc.pid, '| lệnh:', ' '.join(cmd))
if N_GPU < 2:              # chỉ 1 thiết bị: chờ xong rồi mới train baseline
    jepa_proc.wait()
""")

md("""
## 5. Baseline MAE (song song trên GPU thứ hai)
MAE dùng **cùng ViT-Tiny của repo**, cùng augmentation (RandomResizedCrop 0.3–1 + lật ngang), cùng số epoch.
Khác biệt duy nhất là **mục tiêu học**: che ngẫu nhiên 75% patch rồi một decoder nhỏ (4 block, 128 chiều)
tái tạo **pixel** (đã chuẩn hoá theo patch) của phần bị che.
""")
code(r"""
xtr_t, xte_t = to_gpu_tensor(xtr, DEV_AUX), to_gpu_tensor(xte, DEV_AUX)
ytr_t, yte_t = torch.as_tensor(ytr, device=DEV_AUX), torch.as_tensor(yte, device=DEV_AUX)
t0 = time.time()
mae = train_mae(xtr_t, DEV_AUX, MAE_DIR, epochs=EPOCHS, batch_size=BS,
                ckpt_epochs=(EPOCHS // 2, EPOCHS), warmup_epochs=1 if SMOKE else 10)
print(f'MAE xong trong {time.time() - t0:.0f}s')
""")

md("""
## 6. Baseline supervised (train từ đầu có nhãn)
Cùng ViT-Tiny + một lớp linear, train end-to-end với 100%, 10% và 1% nhãn (tập con cân bằng lớp, giống tập
con dùng cho linear probe). Đây là câu hỏi then chốt của self-supervised: **khi ít nhãn**, encoder pretrain
không nhãn + linear probe có thắng được train từ đầu không?
""")
code(r"""
sup_acc, sup_models = {}, {}
ipe = len(xtr) // BS
for frac in (1.0, 0.1, 0.01):
    idx = torch.as_tensor(balanced_subset(ytr, frac), device=DEV_AUX)
    steps = (EPOCHS * ipe) if frac == 1.0 else (20 if SMOKE else 3000)
    model, acc = train_supervised(xtr_t[idx], ytr_t[idx], xte_t, yte_t, DEV_AUX, steps=steps,
                                  batch_size=BS, tag=f'sup {frac:g}', print_every=max(1, steps // 5))
    sup_acc[f'linear_{frac:g}'] = acc
    sup_models[frac] = model
print(sup_acc)
""")

md("Chờ I-JEPA chạy xong (nếu đang chạy song song) và xem phần cuối log của repo:")
code(r"""
rc = jepa_proc.wait(); jepa_log.close()
print(f'I-JEPA return code {rc}, tổng thời gian {time.time() - t_jepa:.0f}s')
print(''.join(open(os.path.join(JEPA_DIR, 'train_stdout.log')).readlines()[-8:]))
assert rc == 0, 'I-JEPA training failed — xem train_stdout.log'
print(sorted(os.listdir(JEPA_DIR)))
""")

md("""
## 7. Đánh giá encoder đóng băng
Với mỗi encoder: lấy trung bình các token ở lớp cuối → vector 192 chiều. Với I-JEPA dùng **target encoder
(EMA)** như trong paper. Sau đó:
- **Linear probe** với 100% / 10% / 1% nhãn (500 ảnh có nhãn ở mức 1%).
- **kNN** (k=20, cosine) trên toàn bộ tập train — không cần train thêm gì.
- `feat_std` = độ lệch chuẩn trung bình của feature; gần 0 nghĩa là **sụp đổ biểu diễn** (collapse).

Lưu ý tên checkpoint của repo: `jepa-ep50` được lưu sau 49 epoch (lệch 1 do code gốc), `jepa-latest` là
checkpoint cuối. Bảng dưới ghi đúng số epoch đọc từ checkpoint.
""")
code(r"""
DEV_EVAL = torch.device('cuda:0') if N_GPU else torch.device('cpu')
xtr_e, xte_e = to_gpu_tensor(xtr, DEV_EVAL), to_gpu_tensor(xte, DEV_EVAL)
ytr_e, yte_e = torch.as_tensor(ytr, device=DEV_EVAL), torch.as_tensor(yte, device=DEV_EVAL)
probe_steps = 50 if SMOKE else 3000

encoders = {}
seed_all(0); encoders['Random init'] = build_vit('vit_tiny', 32, 4)
for p in sorted(glob.glob(f'{MAE_DIR}/mae-ep*.pth.tar'), key=lambda s: int(s.split('ep')[-1].split('.')[0])):
    enc = build_vit('vit_tiny', 32, 4); ck = torch.load(p, map_location='cpu')
    enc.load_state_dict(ck['encoder']); encoders[f"MAE ep{ck['epoch']}"] = enc
jepa_ckpts = {}
for p in glob.glob(f'{JEPA_DIR}/jepa-*.pth.tar'):
    enc, ep = load_ijepa_encoder(p, 'vit_tiny', 32, 4)
    jepa_ckpts[ep] = enc
for ep in sorted(jepa_ckpts):
    encoders[f'I-JEPA ep{ep}'] = jepa_ckpts[ep]

results, test_feats = {}, {}
for name, enc in encoders.items():
    t0 = time.time()
    results[name], test_feats[name] = evaluate_encoder(enc.to(DEV_EVAL), xtr_e, ytr_e, xte_e, yte_e,
                                                        probe_steps=probe_steps)
    enc.cpu(); print(f'{name:16s} {results[name]}  ({time.time() - t0:.0f}s)')
results['Supervised (từ đầu)'] = dict(sup_acc)
test_feats['Supervised (từ đầu)'] = extract_features(sup_models[1.0].encoder.to(DEV_EVAL), xte_e)
with open(f'{OUT}/results.json', 'w', encoding='utf-8') as f:
    json.dump(results, f, indent=2, ensure_ascii=False)

cols = ['linear_1', 'linear_0.1', 'linear_0.01', 'knn']
table = pd.DataFrame(results).T.reindex(columns=cols + ['feat_std'])
table[cols] = (table[cols] * 100).round(2)
table.columns = ['100% nhãn', '10% nhãn', '1% nhãn', 'kNN (k=20)', 'feat_std']
table
""")

md("""
Với các mô hình self-supervised, cột "x% nhãn" là **linear probe trên encoder đóng băng**; với *Supervised*
là **train end-to-end từ đầu** trên đúng tập con đó.
""")
code(r"""
last_mae = [k for k in results if k.startswith('MAE')][-1]
last_jepa = [k for k in results if k.startswith('I-JEPA')][-1]
final = {'Random init': results['Random init'], last_mae: results[last_mae],
         last_jepa: results[last_jepa], 'Supervised (từ đầu)': results['Supervised (từ đầu)']}
viz.plot_accuracy_bars(final, ['linear_1', 'linear_0.1', 'linear_0.01'], ['100% nhãn', '10% nhãn', '1% nhãn'],
                       path=f'{FIG}/accuracy.png', title='CIFAR-10 — độ chính xác theo lượng nhãn'); plt.show()
""")

md("""
## 8. t-SNE của embedding (tập test)
Cùng 3 000 ảnh test, chiếu embedding xuống 2D. Encoder tốt sẽ cho các cụm màu (lớp) tách bạch hơn —
dù I-JEPA **chưa từng thấy nhãn**.
""")
code(r"""
tsne_feats = {k: test_feats[k] for k in ['Random init', last_mae, last_jepa, 'Supervised (từ đầu)']}
viz.plot_tsne(tsne_feats, yte, n=min(3000, len(yte)), path=f'{FIG}/tsne.png'); plt.show()
""")

md("""
## 9. Đường loss khi pretrain
Loss của I-JEPA đọc từ file CSV do repo ghi (`jepa_r0.csv`). Hai loss **không so sánh trực tiếp được**
(SmoothL1 trên embedding vs MSE trên pixel). Lưu ý: loss I-JEPA thấp **không** đồng nghĩa biểu diễn tốt
(một encoder sụp đổ cũng cho loss ≈ 0) — vì vậy phải nhìn kèm linear probe và `feat_std`.
""")
code(r"""
viz.plot_losses({'I-JEPA (SmoothL1 trên embedding)': (f'{JEPA_DIR}/jepa_r0.csv', 'loss'),
                 'MAE (MSE trên pixel bị che)': (f'{MAE_DIR}/mae_r0.csv', 'loss')},
                path=f'{FIG}/losses.png'); plt.show()
""")

md("""
## 10. MAE tái tạo pixel — I-JEPA thì không
MAE phải tốn năng lực mô hình để vẽ lại chi tiết pixel (thường ra ảnh mờ). I-JEPA chỉ cần dự đoán
**ngữ nghĩa** của vùng bị che trong không gian biểu diễn — đây là lý do paper cho rằng I-JEPA học được
đặc trưng ngữ nghĩa tốt hơn với cùng chi phí.
""")
code(r"""
mae.eval(); torch.manual_seed(1)
x = normalize(xte_t[:8])
masked_in, recon = mae.reconstruct(x)
viz.plot_mae_recon(x, masked_in, recon, path=f'{FIG}/mae_recon.png', n=8); plt.show()
""")

md("## 11. Tổng kết tự động từ kết quả")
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
**Đọc kết quả:**
- I-JEPA vs Random: chênh lệch cho thấy lượng tri thức encoder học được **chỉ từ ảnh không nhãn**.
- I-JEPA vs MAE (cùng kiến trúc, cùng số epoch): dự đoán trong **không gian biểu diễn** so với dự đoán **pixel**,
  đặc biệt rõ ở linear probe / kNN (encoder đóng băng).
- I-JEPA vs Supervised ở 1% / 10% nhãn: lợi ích của self-supervised khi nhãn khan hiếm.

*Giới hạn:* ViT-Tiny, 100 epoch, ảnh 32×32 nhỏ hơn rất nhiều so với thiết lập của paper (ViT-H, 300 epoch,
ImageNet 224px), nên con số tuyệt đối thấp hơn; điều cần quan sát là **xu hướng so sánh**.
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={
    'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'},
    'language_info': {'name': 'python'}})
out = os.path.join(HERE, '01_cifar10.ipynb')
nbf.write(nb, out)
print('wrote', out, len(cells), 'cells')
