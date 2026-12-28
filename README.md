# T1-Train — Booster T1 RoboCup 3D (`RCSSServerMJ`) MJX RL Training Suite

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/CFn-ovo/T1-Train/blob/main/notebooks/T1_Train_Colab.ipynb)

Standalone, lightweight **MuJoCo MJX + Brax Asymmetric PPO** reinforcement learning codebase for training **Booster T1** foundational soccer locomotion policies (**Walk** & **Get-Up**), strictly aligned with **RoboCup 3D Soccer Simulation League (`RCSSServerMJ` / `rcsssmj==0.2.1`)** and drop-in compatible with **[XiangruiJiang/ApolloCodebase](https://github.com/XiangruiJiang/ApolloCodebase)**.

---

## Highlights

- **100% Protocol Alignment with `RCSSServerMJ` & `ApolloCodebase`**
  - Exact 23-joint ordering (`Head_yaw` .. `Right_Ankle_Roll`), `rcsssmj` effector mapping (`he1` .. `rle6`), default standing pose `kDefaultPosRad[23]`, `Kp`/`Kd` PD gains, and 50 Hz control (`timestep=0.005`, `n_substeps=4`).
  - **Walk (`walk/policy.onnx`)**: static `[1, 78] -> [1, 23]` ONNX graph, velocity command ranges `vx ∈ [-0.5, 1.0]`, `vy ∈ [-0.5, 0.5]`, `wz ∈ [-0.5, 0.5]`, head observations zero-masked, absolute default-pose offset control (`target = kDefaultPosRad + clip(act, -5, 5) * 0.25`). Trains `legs12` by default (configurable to `body21`) with upper-body/head zero-padded inside the exported ONNX graph.
  - **Get-Up (`getup/policy.onnx`)**: static `[1, 75] -> [1, 23]` ONNX graph covering supine, prone, and left/right side-lying initial falls, **relative joint delta control** (`target = current_q + clip(act, -5, 5) * 0.6`), upright threshold `gravity_body.z < -0.85`. Trains `body21` by default (configurable to `all23`) with head zero-padded inside the exported ONNX graph.
- **Asymmetric Actor-Critic + Sim2Sim Domain Randomization**
  - Actor receives only legal `rcsssmj` proprioceptive sensors (body gyro, projected gravity, joint positions/velocities, previous action).
  - Critic additionally receives privileged body linear velocity, torso height, foot contacts, external push vector, and randomized physics parameters.
  - Moderate competition-grade domain randomization (turf friction, torso mass offset, joint damping scale, sensor noise, 1-step action delay, and random planar velocity pushes).
- **Offline Out-of-the-Box Vendored T1 Assets**
  - Full Apache-2.0 Booster T1 MJCF model and 14 STL meshes from `rcsssmj` are vendored under `assets/t1/`, alongside generated CPU (`t1_rcsssmj_scene.xml`) and MJX GPU (`t1_mjx.xml`) scenes.
- **Complete Deliverables**
  - Static `.onnx` weights + ApolloCodebase drop-in directory (`apollo_ready/assets/networks/{walk,getup}/policy.onnx`) + portable `.pkl` checkpoints with auto-resume.
  - Training metrics (`train_metrics.csv`, TensorBoard `tb/`) and MuJoCo CPU Sim2Sim evaluation exports (`eval_summary.json`, `eval_episodes.csv`, `rollout_trajectories.npz`, `rollout_sample.csv`, `eval_plots.png`, `train_curves.png`, and EGL-rendered `eval_demo.mp4`).
  - Minimal Python `RCSSServerMJ` TCP client (`src/t1_train/rcsssmj_client.py`) with automatic Walk ↔ Get-Up switching.
  - One-click Google Colab Notebook (`notebooks/T1_Train_Colab.ipynb`) with automatic T4 / L4 / A100 preset selection, Google Drive persistence, and `.zip` export.

---

## Repository Structure

```text
T1-Train/
├── assets/t1/                    # Vendored Booster T1 XML, STL meshes, CPU & MJX scene XMLs
├── configs/
│   ├── walk.yaml                 # Competition-grade Walk task, DR, PPO, and GPU presets
│   └── getup.yaml                # Competition-grade Get-Up task, DR, PPO, and GPU presets
├── notebooks/
│   └── T1_Train_Colab.ipynb      # One-click Google Colab training & evaluation notebook
├── scripts/
│   ├── train_walk.py             # Train Walk policy
│   ├── train_getup.py            # Train Get-Up policy
│   ├── eval_policy.py            # Run MuJoCo CPU Sim2Sim evaluation + video + CSV/NPZ export
│   └── run_rcsssmj_client.py     # Connect Python Walk+Get-Up ONNX client to live RCSSServerMJ
├── src/t1_train/
│   ├── robot_spec.py             # Single source of truth for T1 joints, PD gains, and ONNX contracts
│   ├── assets_builder.py         # Generates t1_rcsssmj_scene.xml and t1_mjx.xml
│   ├── envs/                     # MJX base, T1WalkEnv, and T1GetUpEnv
│   ├── training/                 # GPU auto-presets, portable checkpoints, Brax Asymmetric PPO trainer
│   ├── export_onnx.py            # Pure onnx.helper static exporter + ONNXRuntime parity check
│   ├── eval.py                   # Standard MuJoCo CPU Sim2Sim evaluator + EGL MP4 renderer
│   ├── rcsssmj_client.py         # TCP LPM S-expression RCSSServerMJ client
│   └── cli.py                    # Unified `t1-train` CLI
└── tests/                        # Unit, ONNX parity, and live headless RCSSServerMJ integration tests
```

---

## Quick Start

### Option A: Google Colab (Recommended for GPU Training)

1. Click the **Open in Colab** badge at the top (or open `notebooks/T1_Train_Colab.ipynb` in Google Colab).
2. Select **Runtime → Change runtime type → GPU** (`A100`, `L4`, or free `T4`).
3. Click **Runtime → Run all**. The notebook automatically detects your GPU tier, mounts Google Drive for checkpoint resume, trains Walk & Get-Up, verifies them in MuJoCo CPU and headless `RCSSServerMJ`, renders `.mp4` videos, and downloads the full `.zip` bundle.

### Option B: Local Linux / Cloud GPU

> **Important version pin**: `rcsssmj==0.2.1` requires `mujoco==3.5.0`. Always keep `mujoco==3.5.0` and `mujoco-mjx==3.5.0` pinned together to avoid `libmujoco.so` ABI mismatches.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e . --no-deps
```

#### Train Walk & Get-Up

```bash
# Auto-detect GPU (a100 / l4 / t4 / cpu), or pass --smoke-test for a fast verification run
python scripts/train_walk.py --output-dir runs/walk --auto-resume
python scripts/train_getup.py --output-dir runs/getup --auto-resume

# Fast smoke test on CPU
python scripts/train_walk.py --output-dir runs/walk_smoke --smoke-test
python scripts/train_getup.py --output-dir runs/getup_smoke --smoke-test
```

#### Evaluate in Standard MuJoCo CPU (Sim2Sim + Data Files + Video)

```bash
MUJOCO_GL=egl python scripts/eval_policy.py \
  --task walk \
  --onnx runs/walk/policy.onnx \
  --output-dir runs/walk/eval \
  --episode-steps 300

MUJOCO_GL=egl python scripts/eval_policy.py \
  --task getup \
  --onnx runs/getup/policy.onnx \
  --output-dir runs/getup/eval \
  --episode-steps 300
```

#### Test Directly Against `RCSSServerMJ`

Terminal 1 — start the official RoboCup 3D MuJoCo server:
```bash
rcssservermj --host 127.0.0.1 --aport 60000 --mport 60001
```

Terminal 2 — connect the Python Booster T1 ONNX client:
```bash
python scripts/run_rcsssmj_client.py \
  --host 127.0.0.1 --port 60000 \
  --walk-onnx runs/walk/policy.onnx \
  --getup-onnx runs/getup/policy.onnx \
  --mode auto --vx 0.6 --vy 0.0 --wz 0.0 --max-steps 500 \
  --log-dir runs/rcsssmj_test
```

---

## Deploying into `XiangruiJiang/ApolloCodebase`

After training completes, copy the exported static ONNX networks directly into `ApolloCodebase`:

```bash
cp runs/walk/apollo_ready/assets/networks/walk/policy.onnx \
   /path/to/ApolloCodebase/assets/networks/walk/policy.onnx

cp runs/getup/apollo_ready/assets/networks/getup/policy.onnx \
   /path/to/ApolloCodebase/assets/networks/getup/policy.onnx
```

No C++ modifications are needed: both models enforce the exact static shapes (`[1, 78] -> [1, 23]` and `[1, 75] -> [1, 23]`), joint ordering, observation masking, and absolute/relative action scaling expected by `WalkRunner` and `GetupRunner`.

---

## GPU Preset Guide

| Preset | Target GPU | `num_envs` | `batch_size` | Default Walk Steps | Default Get-Up Steps | Est. Time / Policy |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `a100` | A100 / H100 / RTX 4090 | 4096 | 1024 | 120M | 100M | ~25–45 min |
| `l4` | L4 / A10 / V100 | 2048 | 512 | 80M | 70M | ~35–55 min |
| `t4` | Colab Free T4 (16 GB) | 1024 | 256 | 50M | 45M | ~35–60 min |
| `smoke_test` | CPU / Quick CI | 4 | 4 | 256 | 256 | < 1 min |

---

## Running Tests

```bash
MUJOCO_GL=egl pytest
```

---

## License & Credits

- Training code in this repository is released under the MIT License.
- Vendored Booster T1 MJCF and STL assets (`assets/t1/`) are adapted from `rcsssmj` (MIT) and `BoosterRobotics/booster_gym` (Apache-2.0; see `assets/t1/LICENSE`).
- ONNX interface contracts align with [XiangruiJiang/ApolloCodebase](https://github.com/XiangruiJiang/ApolloCodebase).