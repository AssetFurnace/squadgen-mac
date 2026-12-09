# squadgen-mac Rules

Public MIT wrapper and Apple Silicon MPS + C++17 port for `microsoft/SQuadGen` and `xueyuhanlang/QuadTools4SquadGen`.

- Keep upstream patches minimal and cleanly separated under `patches/`.
- Never commit cloned `SQuadGen/` checkouts, `.venv/`, model weights (`*.safetensors`), or generated meshes (`results/`).
- Keep commits small, single-purpose, and reversible.
- Add a user-facing line in `CHANGELOG.md` under `## [Unreleased]` with every change.
