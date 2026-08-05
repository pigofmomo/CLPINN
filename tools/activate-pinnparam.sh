#!/usr/bin/env bash

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
USER_ROOT="$(dirname "$PROJECT_ROOT")"
PINN_CONDA_ROOT="${PINN_CONDA_ROOT:-$USER_ROOT/anaconda3}"
PINN_CONDA_ENV="${PINN_CONDA_ENV:-pinnparam}"

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  echo "请使用 source tools/activate-pinnparam.sh，使环境设置保留在当前 shell。" >&2
  exit 2
fi

if [[ ! -f "$PINN_CONDA_ROOT/etc/profile.d/conda.sh" ]]; then
  echo "找不到 Conda 初始化脚本：$PINN_CONDA_ROOT/etc/profile.d/conda.sh" >&2
  return 1
fi

source "$PINN_CONDA_ROOT/etc/profile.d/conda.sh"
conda activate "$PINN_CONDA_ENV" || return 1
export DDE_BACKEND=pytorch

# Default to the first GPU, while allowing multi-GPU overrides.
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

cd "$PROJECT_ROOT" || return 1
