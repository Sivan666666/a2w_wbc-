#!/usr/bin/env bash
# Source in a fresh Bash process. Default is CPU-only and performs no GPU probe.
_unifp_script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export UNIFP_CODE="$(cd -- "$_unifp_script_dir/.." && pwd)"
export UNIFP_ROOT="$(cd -- "$UNIFP_CODE/.." && pwd)"
export UNIFP_ENV="$UNIFP_ROOT/envs/unifp"
if [[ ! -x "$UNIFP_ENV/bin/python" ]]; then
    printf '%s\n' "Missing environment: $UNIFP_ENV" >&2
    return 1
fi
export PATH="$UNIFP_ENV/bin:$PATH"
export CONDA_PREFIX="$UNIFP_ENV"
export CONDA_DEFAULT_ENV="$UNIFP_ENV"
unset PYTHONHOME
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
# Deliberately replace an inherited Python path from other projects.
export PYTHONPATH="$UNIFP_CODE:$UNIFP_ROOT/third_party/isaacgym/python"
export CONDA_PKGS_DIRS="$UNIFP_ROOT/cache/conda-pkgs"
export CONDA_ENVS_PATH="$UNIFP_ROOT/envs" CONDA_REGISTER_ENVS=false
export PIP_CACHE_DIR="$UNIFP_ROOT/cache/pip"
export XDG_CACHE_HOME="$UNIFP_ROOT/cache/xdg"
export __GL_SHADER_DISK_CACHE_PATH="$UNIFP_ROOT/cache/shaders"
export MESA_SHADER_CACHE_DIR="$UNIFP_ROOT/cache/shaders"
export VK_PIPELINE_CACHE_DIR="$UNIFP_ROOT/cache/shaders"
export TORCH_EXTENSIONS_DIR="$UNIFP_ROOT/cache/torch_extensions"
export CUDA_CACHE_PATH="$UNIFP_ROOT/cache/cuda"
export MPLCONFIGDIR="$UNIFP_ROOT/cache/matplotlib"
export WANDB_DIR="$UNIFP_ROOT/runs/wandb"
export WANDB_CACHE_DIR="$UNIFP_ROOT/cache/wandb"
export WANDB_CONFIG_DIR="$UNIFP_ROOT/cache/wandb-config"
export WANDB_DATA_DIR="$UNIFP_ROOT/cache/wandb-data"
export WANDB_MODE=offline
export TMPDIR="$UNIFP_ROOT/tmp"
export CUDA_HOME="$UNIFP_ROOT/support/blackwell/cuda-12.8"
export CUDA_PATH="$CUDA_HOME" NVTOOLSEXT_PATH="$CUDA_HOME"
export PATH="$UNIFP_ENV/bin:$CUDA_HOME/bin:$PATH"
export CUDACXX="$CUDA_HOME/bin/nvcc"
export CC=/usr/bin/gcc CXX=/usr/bin/g++ CUDAHOSTCXX=/usr/bin/g++
export NVCC_PREPEND_FLAGS="" TORCH_CUDA_ARCH_LIST=12.0
export CUDNN_ROOT="$UNIFP_ENV/lib/python3.8/site-packages/nvidia/cudnn"
export CUDNN_INCLUDE_DIR="$CUDNN_ROOT/include"
export CUDNN_LIBRARY="$CUDNN_ROOT/lib/libcudnn.so.9"
unset CUDNN_LIB_DIR
export CMAKE_PREFIX_PATH="$UNIFP_ENV"
# Do not inherit library search paths belonging to another project.
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:$UNIFP_ENV/lib:$UNIFP_ENV/targets/x86_64-linux/lib:$CUDNN_ROOT/lib"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MAX_JOBS=2
export MPLBACKEND=Agg
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=""
unset VK_INSTANCE_LAYERS VK_LAYER_PATH VIDEO2DOOR_VK_DEVICE_INDEX
export VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json NODEVICE_SELECT=1
export UNIFP_GRAPHICS_DEVICE_ID=0
mkdir -p "$TMPDIR" "$CUDA_CACHE_PATH" "$TORCH_EXTENSIONS_DIR" "$MPLCONFIGDIR" \
    "$XDG_CACHE_HOME" "$UNIFP_ROOT/cache/shaders" "$WANDB_DIR" "$WANDB_CACHE_DIR" "$WANDB_CONFIG_DIR" "$WANDB_DATA_DIR"
if [[ -n "${UNIFP_GPU_UUID:-}" ]]; then
    # Only the GPU launcher sets this, after acquiring the shared UUID lease.
    export CUDA_VISIBLE_DEVICES="$UNIFP_GPU_UUID"
    _unifp_uuid="${UNIFP_GPU_UUID#GPU-}"
    _unifp_uuid="${_unifp_uuid//-/}"
    export VIDEO2DOOR_VK_DEVICE_INDEX="$(env -u VK_INSTANCE_LAYERS -u VK_LAYER_PATH \
        "$UNIFP_ROOT/support/blackwell/probe_vulkan" | \
        awk -v uuid="$_unifp_uuid" '$NF == "UUID=" uuid {gsub(":", "", $2); print $2}')"
    if [[ -z "$VIDEO2DOOR_VK_DEVICE_INDEX" ]]; then
        printf '%s\n' 'Unable to match CUDA and Vulkan GPU UUIDs.' >&2
        return 1
    fi
    export VK_LAYER_PATH="$UNIFP_ROOT/support/blackwell/vulkan-layer"
    # Existing binary reads this established variable and layer name.
    export VK_INSTANCE_LAYERS=VK_LAYER_VIDEO2DOOR_device_select
fi
unset _unifp_script_dir _unifp_uuid
