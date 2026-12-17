#!/usr/bin/env bash
# Source in a fresh Bash process. Default is CPU-only and performs no GPU probe.
# Strictly isolates all caches, tmp, config, data, and Isaac Sim portable root under /data/zyf/unifp.
_unifp_script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export UNIFP_CODE="$(cd -- "$_unifp_script_dir/.." && pwd)"
export UNIFP_ROOT="$(cd -- "$UNIFP_CODE/.." && pwd)"
export UNIFP_ISAACLAB_ENV="$UNIFP_ROOT/envs/isaaclab"
export UNIFP_ISAACLAB_ROOT="$UNIFP_ROOT/third_party/IsaacLab"
export UNIFP_A2W_WBC_ROOT="$UNIFP_ROOT/third_party/a2w_wbc"
export UNIFP_ISAACLAB_USD_CACHE="$UNIFP_ROOT/cache/isaaclab_usd"
export UNIFP_ISAACSIM_PORTABLE_ROOT="$UNIFP_ROOT/cache/isaacsim_5.1.0"

if [[ ! -x "$UNIFP_ISAACLAB_ENV/bin/python" ]]; then
    printf '%s\n' "Missing Isaac Lab environment: $UNIFP_ISAACLAB_ENV" >&2
    return 1
fi

export PATH="$UNIFP_ISAACLAB_ENV/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
export VIRTUAL_ENV="$UNIFP_ISAACLAB_ENV"
unset PYTHONHOME CONDA_PREFIX CONDA_DEFAULT_ENV LD_LIBRARY_PATH
export PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$UNIFP_CODE:$UNIFP_A2W_WBC_ROOT/reproduction/hip_a"

# Strictly redirect every cache, config, data, and temp path away from / and /home.
export TMPDIR="$UNIFP_ROOT/tmp"
export PIP_CACHE_DIR="$UNIFP_ROOT/cache/pip_isaaclab"
export XDG_CACHE_HOME="$UNIFP_ROOT/cache/xdg_isaaclab"
export XDG_CONFIG_HOME="$UNIFP_ROOT/config/isaaclab"
export XDG_DATA_HOME="$UNIFP_ROOT/share/isaaclab"
export CUDA_CACHE_PATH="$UNIFP_ROOT/cache/cuda"
export TORCH_HOME="$UNIFP_ROOT/cache/torch"
export TORCH_EXTENSIONS_DIR="$UNIFP_ROOT/cache/torch_extensions_py311"
export WARP_CACHE_PATH="$UNIFP_ROOT/cache/warp"
export __GL_SHADER_DISK_CACHE_PATH="$UNIFP_ROOT/cache/shaders_isaaclab"
export MESA_SHADER_CACHE_DIR="$UNIFP_ROOT/cache/shaders_isaaclab"
export VK_PIPELINE_CACHE_DIR="$UNIFP_ROOT/cache/shaders_isaaclab"
export MPLCONFIGDIR="$UNIFP_ROOT/cache/matplotlib"
export WANDB_DIR="$UNIFP_ROOT/runs/wandb"
export WANDB_CACHE_DIR="$UNIFP_ROOT/cache/wandb"
export WANDB_CONFIG_DIR="$UNIFP_ROOT/cache/wandb-config"
export WANDB_DATA_DIR="$UNIFP_ROOT/cache/wandb-data"
export WANDB_MODE=offline
export OMNI_KIT_ACCEPT_EULA=Y
export MPLBACKEND=Agg
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export MAX_JOBS=2
export CUDA_DEVICE_ORDER=PCI_BUS_ID

# CPU-only by default; only the shared-GPU launcher sets UNIFP_GPU_UUID after flock admission.
export CUDA_VISIBLE_DEVICES=""
unset NVIDIA_VISIBLE_DEVICES UNIFP_PHYS_GPU_INDEX UNIFP_ISAACLAB_KIT_ARGS
unset VK_INSTANCE_LAYERS VK_LAYER_PATH VIDEO2DOOR_VK_DEVICE_INDEX

mkdir -p \
    "$TMPDIR" "$PIP_CACHE_DIR" "$XDG_CACHE_HOME" "$XDG_CONFIG_HOME" "$XDG_DATA_HOME" \
    "$CUDA_CACHE_PATH" "$TORCH_HOME" "$TORCH_EXTENSIONS_DIR" "$WARP_CACHE_PATH" \
    "$UNIFP_ROOT/cache/shaders_isaaclab" "$MPLCONFIGDIR" \
    "$UNIFP_ISAACLAB_USD_CACHE" "$UNIFP_ISAACSIM_PORTABLE_ROOT" \
    "$WANDB_DIR" "$WANDB_CACHE_DIR" "$WANDB_CONFIG_DIR" "$WANDB_DATA_DIR"

if [[ -n "${UNIFP_GPU_UUID:-}" ]]; then
    export CUDA_VISIBLE_DEVICES="$UNIFP_GPU_UUID"
    export NVIDIA_VISIBLE_DEVICES="$UNIFP_GPU_UUID"
    _unifp_phys_gpu="$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader | \
        awk -F', *' -v u="$UNIFP_GPU_UUID" '$2 == u {print $1}')"
    if [[ -z "$_unifp_phys_gpu" || ! "$_unifp_phys_gpu" =~ ^[0-9]+$ ]]; then
        printf '%s\n' "Unable to map UNIFP_GPU_UUID=$UNIFP_GPU_UUID to physical GPU index." >&2
        return 1
    fi
    export UNIFP_PHYS_GPU_INDEX="$_unifp_phys_gpu"
    export UNIFP_ISAACLAB_KIT_ARGS="--portable-root $UNIFP_ISAACSIM_PORTABLE_ROOT --/renderer/multiGpu/enabled=false --/renderer/activeGpu=$UNIFP_PHYS_GPU_INDEX --/physics/cudaDevice=0"
fi

unset _unifp_script_dir _unifp_phys_gpu
