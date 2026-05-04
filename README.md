# 2D Iterative Depth-Enhancement Pipeline (Relative)

Port of the LFUIE paper's depth↔enhancement progressive loop to monocular 2-D RGB images. Uses Depth Anything v2 Small (frozen, relative depth) as the depth backbone and a 4-level U-Net with per-level DepthModBlocks as the trainable enhancement network.

Depth output is per-image min-max normalized to [0, 1] — no real-world distances, but the cleanest-looking depth maps on out-of-distribution inputs (including underwater).

---

## Setup

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r pipeline_2d_relative/requirements.txt
```

The first depth-backbone load downloads Depth Anything v2 Small (~100 MB) from HuggingFace into the HF cache automatically.

Use `.venv/bin/python -m ...` for all commands below — the pip/pytest shebangs may point to a stale path.

---

## Inference

Single image (can also do directories):

```bash
.venv/bin/python -m pipeline_2d_relative.infer \
    --input custom_images/Fish_laser.JPG \
    --output outputs/Fish_laser_relative.png \
    --checkpoint checkpoints_2d/best.pth \
    --device mps
```


Flags:
- `--depth-model <id-or-dir>` — override the HF model id; e.g. `checkpoints/dav2_underwater/final` to use Hypersim-fine-tuned weights.
- `--no-save-depth` — skip writing the `<stem>_depth.png` companion file.
- `--depth-colormap turbo|gray` — colormap for depth visualization (default `turbo`).
- `--resize-w / --resize-h` — input resolution (default 640×360).
- `--num-stages` — iterative pipeline depth (default 3).
- `--device mps|cuda|cpu` — tells pytorch where to run tensor operations
---

## Training

Full run on Apple Silicon:

```bash
.venv/bin/python -m pipeline_2d_relative.train \
    --data-root pngdata \
    --out checkpoints_2d \
    --epochs 200 --batch-size 4 --patch-size 256 \
    --device mps
```

Resume from a checkpoint:

```bash
.venv/bin/python -m pipeline_2d_relative.train \
    --resume checkpoints_2d/latest.pth --epochs 200 --device mps
```

Checkpoints land in `checkpoints_2d/`: `best.pth` (best val PSNR), `latest.pth`, `args.json`, `training_log.jsonl`.

---

## Evaluate

```bash
.venv/bin/python -m pipeline_2d_relative.evaluate \
    --data-root pngdata \
    --checkpoint checkpoints_2d/best.pth
```

Reports `mean_in_psnr`, `mean_out_psnr`, `delta_psnr`, `mean_out_ssim`, and per-scene metrics.

---

## Visualize

Renders a triptych (input | depth | output) per image:

```bash
.venv/bin/python -m pipeline_2d_relative.visualize \
    --input custom_images/Fish_laser.JPG \
    --output outputs/Fish_laser_triptych.png \
    --checkpoint checkpoints_2d/best.pth
```

Or a 4-tile PNG per scene (input | enhanced | depth | GT) over a dataset split:

```bash
.venv/bin/python -m pipeline_2d_relative.visualize \
    --data-root pngdata --split valid \
    --checkpoint checkpoints_2d/best.pth \
    --out-root outputs/2d_viz --device mps
```