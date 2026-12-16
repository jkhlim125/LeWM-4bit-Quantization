#!/bin/zsh
set -e
cd "$(dirname "$0")/.."
export STABLEWM_HOME=$PWD/data
echo "[$(date +%T)] stable-worldmodel at the commit used here"
[ -d stable-worldmodel ] || git clone https://github.com/galilai-group/stable-worldmodel
git -C stable-worldmodel checkout 21446f1ede6d5284e981bd7b47f432b994e6d812
echo "[$(date +%T)] venv"
uv venv --python 3.11 --python-preference only-managed .venv
source .venv/bin/activate
echo "[$(date +%T)] install swm from repo"
uv pip install -r requirements.lock && uv pip install -e "./stable-worldmodel[train,env]" hdf5plugin huggingface_hub zstandard 2>&1 | tail -3
python -c "import torch, stable_worldmodel as swm; print('torch', torch.__version__, 'mps', torch.backends.mps.is_available())"
echo "[$(date +%T)] download weights"
python - <<'PY'
from huggingface_hub import snapshot_download
import os
home=os.environ['STABLEWM_HOME']
for env in ['pusht','tworooms']:
    p=snapshot_download(f'quentinll/lewm-{env}', repo_type='model', local_dir=f'{home}/hf_{env}')
    print('model', env, os.listdir(p))
PY
echo "[$(date +%T)] download datasets"
python - <<'PY'
from huggingface_hub import snapshot_download
import os
home=os.environ['STABLEWM_HOME']
for env in ['tworooms']:
    p=snapshot_download(f'quentinll/lewm-{env}', repo_type='dataset', local_dir=f'{home}/raw_{env}')
    print('dataset', env, os.listdir(p))
PY
echo "[$(date +%T)] decompress tworoom"
mkdir -p $STABLEWM_HOME/datasets
df -h ~ | tail -1
f=$(find $STABLEWM_HOME/raw_tworooms -name "*.zst" | head -1); echo "archive: $f"
case "$f" in
  *.tar.zst) zstd -dc "$f" | tar -x -C $STABLEWM_HOME/datasets ;;
  *.zst) zstd -dc "$f" > $STABLEWM_HOME/datasets/$(basename "${f%.zst}") ;;
esac
ls -la $STABLEWM_HOME/datasets
echo "[$(date +%T)] done"
df -h ~ | tail -1
