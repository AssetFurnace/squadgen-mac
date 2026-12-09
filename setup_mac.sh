#!/usr/bin/env bash
# Native Apple Silicon (MPS + C++17 QuadTools) setup for microsoft/SQuadGen (MIT).
# Usage: ./setup_mac.sh [--skip-weights]
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$ROOT_DIR/SQuadGen"
QUADTOOLS_DIR="$REPO_DIR/QuadTools"
VENV_DIR="$ROOT_DIR/.venv"
CKPT_DIR="$REPO_DIR/ckpts"

SQUADGEN_COMMIT="b00a83b6f2068b9e66cbf195978dbe9c084108ee"
QUADTOOLS_COMMIT="79690defa830dbfe97f01a05945761ed057322aa"

SKIP_WEIGHTS=0
for arg in "$@"; do
  case "$arg" in
    --skip-weights) SKIP_WEIGHTS=1 ;;
    -h|--help)
      echo "Usage: ./setup_mac.sh [--skip-weights]"
      exit 0
      ;;
    *)
      echo "Unknown option: $arg" >&2
      exit 1
      ;;
  esac
done

if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "Error: setup_mac.sh is intended for macOS (Apple Silicon)." >&2
  exit 1
fi

for cmd in git cmake; do
  if ! command -v "$cmd" >/dev/null 2>&1; then
    echo "Error: '$cmd' is required. Install Xcode Command Line Tools / Homebrew cmake." >&2
    exit 1
  fi
done

echo "=== 1. Clone microsoft/SQuadGen + QuadTools4SquadGen (MIT) ==="
if [[ ! -d "$REPO_DIR/.git" ]]; then
  git clone --depth 1 https://github.com/microsoft/SQuadGen.git "$REPO_DIR"
  if [[ "$(git -C "$REPO_DIR" rev-parse HEAD)" != "$SQUADGEN_COMMIT" ]]; then
    git -C "$REPO_DIR" fetch --depth 1 origin "$SQUADGEN_COMMIT"
    git -C "$REPO_DIR" checkout "$SQUADGEN_COMMIT"
  fi
fi

if [[ ! -d "$QUADTOOLS_DIR/.git" ]]; then
  rm -rf "$QUADTOOLS_DIR"
  git clone --depth 1 https://github.com/xueyuhanlang/QuadTools4SquadGen.git "$QUADTOOLS_DIR"
  if [[ "$(git -C "$QUADTOOLS_DIR" rev-parse HEAD)" != "$QUADTOOLS_COMMIT" ]]; then
    git -C "$QUADTOOLS_DIR" fetch --depth 1 origin "$QUADTOOLS_COMMIT"
    git -C "$QUADTOOLS_DIR" checkout "$QUADTOOLS_COMMIT"
  fi
fi

echo "=== 2. Apply Apple Silicon MPS + macOS C++17 patches ==="
if git -C "$REPO_DIR" apply --check "$ROOT_DIR/patches/squadgen-mps.patch" 2>/dev/null; then
  git -C "$REPO_DIR" apply "$ROOT_DIR/patches/squadgen-mps.patch"
  echo "Applied patches/squadgen-mps.patch"
elif git -C "$REPO_DIR" apply --reverse --check "$ROOT_DIR/patches/squadgen-mps.patch" 2>/dev/null; then
  echo "patches/squadgen-mps.patch already applied"
else
  echo "Error: patches/squadgen-mps.patch could not be applied cleanly." >&2
  exit 1
fi

if git -C "$QUADTOOLS_DIR" apply --check "$ROOT_DIR/patches/quadtools-macos.patch" 2>/dev/null; then
  git -C "$QUADTOOLS_DIR" apply "$ROOT_DIR/patches/quadtools-macos.patch"
  echo "Applied patches/quadtools-macos.patch"
elif git -C "$QUADTOOLS_DIR" apply --reverse --check "$ROOT_DIR/patches/quadtools-macos.patch" 2>/dev/null; then
  echo "patches/quadtools-macos.patch already applied"
else
  echo "Error: patches/quadtools-macos.patch could not be applied cleanly." >&2
  exit 1
fi

echo "=== 3. Build QuadTools C++17 binaries natively on macOS ==="
cat > "$QUADTOOLS_DIR/src/external/omp.h" <<'EOF'
#pragma once
static inline int omp_get_thread_num(void) { return 0; }
static inline int omp_get_max_threads(void) { return 1; }
EOF

NCPU="$(sysctl -n hw.ncpu 2>/dev/null || echo 4)"
mkdir -p "$QUADTOOLS_DIR/build"
cmake -S "$QUADTOOLS_DIR" -B "$QUADTOOLS_DIR/build" -DCMAKE_BUILD_TYPE=Release -DUSE_OPENMP=OFF
cmake --build "$QUADTOOLS_DIR/build" -j"$NCPU" --target QuadExtraction QuadQuality

echo "=== 4. Create Python venv & install Mac-compatible packages (no CUDA deps) ==="
PACKAGES=(
  torch torchvision torchaudio
  numpy scipy trimesh einops timm omegaconf torchdiffeq tqdm h5py
  scikit-learn point-cloud-utils xatlas pymeshlab safetensors huggingface_hub matplotlib
  opencv-python-headless
)

if command -v uv >/dev/null 2>&1; then
  if [[ ! -d "$VENV_DIR" ]]; then
    uv venv --python 3.11 "$VENV_DIR"
  fi
  # shellcheck disable=SC1091
  source "$VENV_DIR/bin/activate"
  uv pip install "${PACKAGES[@]}"
else
  if ! command -v python3.11 >/dev/null 2>&1; then
    echo "Error: install 'uv' or 'python3.11' first (e.g. brew install uv)." >&2
    exit 1
  fi
  if [[ ! -d "$VENV_DIR" ]]; then
    python3.11 -m venv "$VENV_DIR"
  fi
  # shellcheck disable=SC1091
  source "$VENV_DIR/bin/activate"
  python -m pip install --upgrade pip
  python -m pip install "${PACKAGES[@]}"
fi

if [[ "$SKIP_WEIGHTS" -eq 0 ]]; then
  echo "=== 5. Download MIT weights (~4.10 GB) from huggingface.co/microsoft/SQuadGen ==="
  mkdir -p "$CKPT_DIR"
  python - "$REPO_DIR" <<'PY'
import sys
from pathlib import Path
from huggingface_hub import hf_hub_download

repo_dir = Path(sys.argv[1])
files = [
    "ckpts/sqdiffuse.safetensors",
    "ckpts/sqdiffuse.yaml",
    "ckpts/sqvae_geomae.safetensors",
    "ckpts/sqvae_geomae.yaml",
]
for rel in files:
    out = hf_hub_download(repo_id="microsoft/SQuadGen", filename=rel, local_dir=str(repo_dir))
    print(f"Downloaded {out}")
PY
else
  echo "=== 5. Skipped weight download (--skip-weights) ==="
fi

echo ""
echo "Setup complete!"
echo "Test with: ./run_mac.sh SQuadGen/examples/test_data/fandisk.ply fandisk_test"
