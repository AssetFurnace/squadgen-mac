# SQuadGen on Apple Silicon (macOS MPS + C++17)

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE) [![Discord](https://img.shields.io/badge/Discord-join-5865F2?logo=discord&logoColor=white)](https://discord.gg/EuY9cQTRUt)

Native **Apple Silicon (macOS MPS + C++17)** runner for [`microsoft/SQuadGen`](https://github.com/microsoft/SQuadGen) and [`xueyuhanlang/QuadTools4SquadGen`](https://github.com/xueyuhanlang/QuadTools4SquadGen) with **zero CUDA dependencies**.

![SQuadGen on Apple Silicon](assets/hero.png)

Upstream SQuadGen targets Linux with CUDA >= 13.0, `nvdiffrast`, `ocnn`, and `torch_cluster`. This repo automates cloning upstream, applying minimal macOS patches, compiling `QuadExtraction` and `QuadQuality` natively with Apple Clang/CMake, and running full Chart Distance Field diffusion + pure-quad extraction locally on Apple Silicon unified memory.

## Quickstart

**Prerequisites:** macOS on Apple Silicon, `git`, `cmake`, and `uv` (or `python3.11`).

```bash
git clone https://github.com/AssetFurnace/squadgen-mac.git
cd squadgen-mac

# Clones upstream SQuadGen + QuadTools, applies Mac patches, compiles C++17 binaries,
# creates .venv, and downloads ~4.10 GB of MIT checkpoints from Hugging Face.
./setup_mac.sh

# Run quad layout generation on any .ply, .obj, .glb, or filelist.json
./run_mac.sh SQuadGen/examples/test_data/fandisk.ply fandisk_test
```

Outputs land under `results/<run_name>/<mesh_name>/gen_000/`:
- `extracted_quad.ply`: extracted quad mesh
- `gen0.glb`: synthesized Chart Distance Field (CDF) visualization
- `extracted_quad_quadquality.json`: loop simplicity, Scaled Jacobian, boundary, and genus metrics
- `timing.json`: per-stage timings

## Verified Apple Silicon Benchmark

Tested on a 32 GB Apple Silicon Mac (`torch 2.15.0` MPS, `float32`, `--mix_precision 0`):

| Mesh | Input Tris | Output Faces | Pure Quads | Open Boundaries | Genus | Scaled Jacobian | MPS Sample | C++17 Extract | Total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `fandisk.ply` | 14,496 | 6,688 | 100% (6,688/6,688) | 0 | 0 | 0.905 | 461.6s | 2.1s | 466.7s |

## What Changed for macOS

All upstream modifications live as clean, inspectable unified diffs under [`patches/`](patches/):

| Component | Upstream Requirement | macOS Apple Silicon Solution | Patch |
|---|---|---|---|
| Device & AMP | `cuda` + `torch.cuda.amp.autocast` | Auto-selects `mps` when available; disables CUDA bf16 autocast on MPS | [`patches/squadgen-mps.patch`](patches/squadgen-mps.patch) |
| ODE Solver | `torchdiffeq.odeint` default float64 | Passes `options={"dtype": torch.float32}` on `mps` (avoids MPS float64 error) | [`patches/squadgen-mps.patch`](patches/squadgen-mps.patch) |
| Point Sampling | `torch_cluster.fps` (CUDA/C++ extension) | 12-line pure-PyTorch Farthest Point Sampling drop-in | [`patches/squadgen-mps.patch`](patches/squadgen-mps.patch) |
| Unused Imports | Top-level `ocnn`, `nvdiffrast`, `tet_render` | Guarded with `try/except ImportError` (not needed for inference); CPU tensor cast in colormap helper | [`patches/squadgen-mps.patch`](patches/squadgen-mps.patch) |
| QuadTools C++17 | MSVC default-arg `PolyMesh & = PolyMesh()` | Split default constructor `EdgeCollapseInfo()` cleanly for Apple Clang C++17 | [`patches/quadtools-macos.patch`](patches/quadtools-macos.patch) |
| OpenMP | System `omp.h` | Minimal single-thread `omp.h` stub + `-DUSE_OPENMP=OFF` | [`setup_mac.sh`](setup_mac.sh) |

## Scope & Limitations

- **Where stock SQuadGen shines:** CAD parts, hard-surface models, mechanical pieces, and simple sculptural shapes with clean chart decompositions (roughly 50 to 400 base charts).
- **Where it is not a fit:** Stock `microsoft/SQuadGen` weights were not trained for detailed organic game characters (hands, faces, armor straps, or thin limbs collapse into simplified block cages unless fine-tuned on character topology).
- **Runtime:** Diffusion sampling runs in `float32` on MPS (~7.5 minutes per mesh on a 32 GB Mac), while `QuadExtraction` runs in ~2 seconds on Apple Silicon CPU.

## More from AssetFurnace

- **[AssetFurnace (image-to-3dlab)](https://github.com/Bingeljell/image-to-3dlab):** our open-source app that turns a picture into a 3D model, locally on your Mac.
- **Follow along:** more Mac ports are on the way. Join the [Discord](https://discord.gg/EuY9cQTRUt) or follow [@bingeljell on X](https://x.com/bingeljell).

## Credits & License

- **Upstream Paper & Code:** [SQuadGen: Generating Simple Quad Layouts via Chart Distance Fields](https://arxiv.org/abs/2604.27329) by Youkang Kong, Yang Liu, Yue Dong, Xin Tong, and Heung-Yeung Shum (`microsoft/SQuadGen`, MIT License).
- **Quad Extraction:** [`xueyuhanlang/QuadTools4SquadGen`](https://github.com/xueyuhanlang/QuadTools4SquadGen) (MIT License).
- **macOS Port & Wrapper Scripts:** [AssetFurnace](https://github.com/AssetFurnace) (MIT License, see [LICENSE](LICENSE)).
