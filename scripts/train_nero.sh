#!/usr/bin/env bash
# Run from the project root in an Isaac Lab environment.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export NERO_CHECKPOINT_DIR="${NERO_CHECKPOINT_DIR:-$root/checkpoints}"
(
  cd "$NERO_CHECKPOINT_DIR"
  sha256sum --check <<'HASHES'
5c1c3e5695c78347c81db7b9f3f1fad354a8745bf1f9585f8fa160441d2eb684  horizontal_20000.pt
89d41835c19d7aee7a1b229310c86269ab206220b89f46c7918abae86b1e9f8d  nf9_6000.pt
HASHES
)
(cd "$root" && echo 'e029b7bb764f8678c688006d4e8a2e3f001df9f359a06cf7111ce93907f1d802  reproduction/apn_force/schedule.npz' | sha256sum --check)
exec "${PYTHON:-python3}" "$root/reproduction/train.py" \
  --experiment nero_v13_n1_horizontal_nr1_nf9 --mode train \
  --output "${1:-$root/outputs/nero_nr1_nf9}" --device cuda:0 --headless \
  --num_envs 4096 --seed 43 --iterations 20000 \
  --variant residual_inputs --position-disturbance --terrain \
  --actor-conditioning response_prediction --actor-fusion append \
  --control-task position --position-reward-boost \
  --eval-interval 10000 --eval-steps 1500
