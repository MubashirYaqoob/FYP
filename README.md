# GEN3D

2D image → our own trained 3D generator → textured mesh → learned simplification (D-QEM: QEM + Transformer) → **low-poly mesh with texture preserved**.

**Status (FYP-1, 40%):** Stage 1 (photo → textured 3D mesh) is built, trained and in the demo.
Stage 2 (our UV-aware QEM, D-QEM features/labels/Transformer, texture baking) is **FYP-2** work;
the demo's low-poly panel is switched off (`demo.show_simplify: false` in `configs/default.yaml`).

See [PLAN.md](PLAN.md) for the roadmap and FYP-1 deliverables.

## Structure
```
configs/          default.yaml (all settings)
scripts/          dataset download, filtering, rendering, preprocessing
gen3d/generator/  encoder (DINOv2 ViT-S/14), occupancy decoder, texture field, mesh extraction
gen3d/simplify/   (FYP-2) QEM, edge features, labels, tokenizer, transformer, D-QEM
gen3d/eval/       metrics (IoU, Chamfer, F-score, PSNR/SSIM/LPIPS)
app/              Gradio demo
notebooks/        Colab/Kaggle training notebooks
data/, outputs/   git-ignored
```

## Run the demo on your own PC (no GPU needed)
1. Install **Python 3.11** (python.org, tick "Add to PATH").
2. Clone and install:
   ```
   git clone https://github.com/MubashirYaqoob/FYP.git GEN
   cd GEN
   py -3.11 -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements-demo.txt
   ```
3. Put the trained model files (not in git, ~166 MB each; get them from the team's shared drive) in
   `outputs/checkpoints/`:
   `best_v1_dining.pt`, `best_v1_chair.pt`, `best_v1.pt`
   (names are set in `configs/default.yaml` → `demo.models`; you need at least the first one).
4. Start it:
   ```
   python app/demo.py
   ```
   The browser opens http://127.0.0.1:7860. The first start needs internet once (downloads the
   DINOv2 encoder, ~90 MB). One photo takes about 10–30 s on CPU.

## Setup (local, Windows)
Needs Python 3.11 (PyTorch does not support 3.15 yet).
```
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -m gen3d.generator.encoder      # smoke test
```

## Setup (Colab / Kaggle, for training)
```
!git clone <repo-url> GEN && cd GEN && pip install -r requirements.txt
```
