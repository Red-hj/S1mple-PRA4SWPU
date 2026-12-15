#!/bin/bash
# 在项目根目录提交：sbatch scripts/q01.slurm [--native]
#SBATCH --partition=hx1hdnormal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=dcu:1
#SBATCH --mem=14G
#SBATCH --time=00:20:00
#SBATCH --job-name=swpu-q01
#SBATCH --output=slurm-%j.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?请通过sbatch提交作业}"
# 在加载工具链前锁定已激活环境的解释器，避免模块修改PATH。
PYTHON_BIN="$(command -v "${PRA4SWPU_PYTHON:-python3}")"
if [[ "$PYTHON_BIN" != /* ]]; then
    PYTHON_BIN="$PWD/$PYTHON_BIN"
fi
unset PYTHONHOME PYTHONPATH
"$PYTHON_BIN" -c 'import sys; print("Python:", sys.executable, sys.version); assert sys.version_info[:2] == (3, 11), "请激活Python 3.11环境，或设置PRA4SWPU_PYTHON为该环境解释器的绝对路径"'
module load compiler/gcc/12.2.0 compiler/dtk/25.04.2
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export PYTHONDONTWRITEBYTECODE=1

# 工具链可能设置其他Python版本的库路径，保留已锁定的环境。
unset PYTHONHOME PYTHONPATH
srun "$PYTHON_BIN" src/q01.py --out "outputs/slurm-${SLURM_JOB_ID}/q01" "$@"
