#!/bin/bash
# Run the assignment on one PACE ICE V100 with gemma4:e4b. Qwen is on the State of Georgia's list of prohibited
# software, which applies to PACE, so this script always uses gemma4:e4b.
#
# From the repo root:
#   mkdir -p logs && sbatch scripts/run_pace.sbatch                 # eval on every database
#   sbatch --export=ALL,DBS=toxicology scripts/run_pace.sbatch      # one database
#
# gemma4:e4b needs Ollama 0.30.9 or newer, newer than PACE's ollama module, so the first job downloads Ollama
# (about 1.4 GB) into ~/scratch/ollama-<version> and later jobs reuse it.
#
#SBATCH --job-name=nl2sql
#SBATCH --partition=ice-gpu
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out

cd "$SLURM_SUBMIT_DIR"
echo "node $(hostname)  $(date)"

export HOSTNAME=$(hostname)
module load llm-python-apis

OLLAMA_VERSION=v0.40.0
OLLAMA_SHA256=c94aa4156b3d13e64ebc2efe5ea53f015384c882be776e6695cfb37fb180d5ad
OLLAMA_DIR=$HOME/scratch/ollama-$OLLAMA_VERSION
if [ ! -x "$OLLAMA_DIR/bin/ollama" ]; then
  echo "downloading Ollama $OLLAMA_VERSION (once)"
  mkdir -p "$OLLAMA_DIR" && tgz="$OLLAMA_DIR.tar.zst"
  curl -fsSL -o "$tgz" "https://github.com/ollama/ollama/releases/download/$OLLAMA_VERSION/ollama-linux-amd64.tar.zst" \
    && echo "$OLLAMA_SHA256  $tgz" | sha256sum -c --quiet \
    && tar --use-compress-program=unzstd -xf "$tgz" -C "$OLLAMA_DIR" && rm -f "$tgz" \
    || { echo "Ollama download failed"; rm -rf "$OLLAMA_DIR" "$tgz"; exit 1; }
fi
export PATH="$OLLAMA_DIR/bin:$PATH"

export OLLAMA_MODELS=$HOME/scratch/.ollama/models          # keep models out of your 30 GB home
# unique port per job: another job may share this node
PORT=$((20000 + SLURM_JOB_ID % 20000))
export OLLAMA_HOST=0.0.0.0:$PORT LLM_API_BASE=http://0.0.0.0:$PORT/v1
export OLLAMA_CONTEXT_LENGTH=16384 OLLAMA_NUM_PARALLEL=4 OLLAMA_VULKAN=0
export LLM_MODEL=gemma4:e4b                                 # overrides .env for this job
mkdir -p "$OLLAMA_MODELS" logs
ollama serve &> "logs/ollama-$SLURM_JOB_ID.log" &
for i in $(seq 1 60); do curl -s "http://$OLLAMA_HOST" >/dev/null && break; sleep 1; done
ollama pull gemma4:e4b > /dev/null 2>&1 || { echo "model pull failed"; exit 1; }
echo "server ready"
# pip install --user -r requirements.txt
# python data_preprocessing/prepare_qasper.py
# python data_preprocessing/prepare_hotpotqa.py
# python query/process_dataset_for_eval.py
# python query/run_e2equery.py
sleep infinity