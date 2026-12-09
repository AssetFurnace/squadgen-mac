#!/usr/bin/env bash
# Run microsoft/SQuadGen inference + QuadExtraction on Apple Silicon MPS.
# Usage: ./run_mac.sh <input.ply|input.obj|input.glb|filelist.json> [run_name] [n_gen]
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: ./run_mac.sh <input.ply|input.obj|input.glb|filelist.json> [run_name] [n_gen]" >&2
  exit 1
fi

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$ROOT_DIR/SQuadGen"
VENV_DIR="$ROOT_DIR/.venv"

INPUT_ARG="$1"
RUN_NAME="${2:-mac_run}"
N_GEN="${3:-1}"

if [[ ! -d "$VENV_DIR" ]]; then
  echo "Error: .venv not found. Run ./setup_mac.sh first." >&2
  exit 1
fi

if [[ ! -f "$REPO_DIR/ckpts/sqdiffuse.safetensors" || ! -f "$REPO_DIR/ckpts/sqvae_geomae.safetensors" ]]; then
  echo "Error: Model checkpoints missing under $REPO_DIR/ckpts/. Run ./setup_mac.sh without --skip-weights." >&2
  exit 1
fi

# Resolve input to an absolute path
if [[ "$INPUT_ARG" = /* ]]; then
  INPUT_PATH="$INPUT_ARG"
else
  INPUT_PATH="$(cd "$(dirname "$INPUT_ARG")" && pwd)/$(basename "$INPUT_ARG")"
fi

if [[ ! -f "$INPUT_PATH" ]]; then
  echo "Error: Input file not found: $INPUT_PATH" >&2
  exit 1
fi

# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"

RESULTS_BASE="$ROOT_DIR/results"
RUN_DIR="$RESULTS_BASE/$RUN_NAME"
mkdir -p "$RUN_DIR"

if [[ "$INPUT_PATH" == *.json ]]; then
  FILELIST="$INPUT_PATH"
else
  INPUT_PREP_DIR="$RUN_DIR/_inputs"
  mkdir -p "$INPUT_PREP_DIR"
  FILELIST="$INPUT_PREP_DIR/filelist.json"
  python - "$INPUT_PATH" "$INPUT_PREP_DIR" "$FILELIST" <<'PY'
import json
import sys
from pathlib import Path
import trimesh

src = Path(sys.argv[1])
prep_dir = Path(sys.argv[2])
filelist_path = Path(sys.argv[3])

ext = src.suffix.lower()
if ext in {".ply", ".obj"}:
    target = src
else:
    mesh = trimesh.load(str(src), force="mesh")
    target = prep_dir / f"{src.stem}.ply"
    mesh.export(str(target))
    print(f"Converted {src.name} -> {target}")

filelist_path.write_text(json.dumps([str(target)], indent=2))
PY
fi

cd "$REPO_DIR"
python infer_sqdiffuse.py \
  --ae_config ckpts/sqvae_geomae.yaml \
  --ae_pth ckpts/sqvae_geomae.safetensors \
  --model_config ckpts/sqdiffuse.yaml \
  --model_pth ckpts/sqdiffuse.safetensors \
  --input_filelist "$FILELIST" \
  --results_dir "$RESULTS_BASE" \
  --name "$RUN_NAME" \
  --n_gen "$N_GEN" \
  --mix_precision 0

echo ""
echo "Done! Outputs saved under: $RUN_DIR"
