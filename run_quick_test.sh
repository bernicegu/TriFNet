#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
PYTHON_BIN="${PYTHON_BIN:-python}"
DEVICE="${DEVICE:-cpu}"
EPOCHS="${EPOCHS:-2}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
OUT_DIR="${OUT_DIR:-test_runs/run_$(date +%Y%m%d_%H%M%S)_$$}"
mkdir -p "$OUT_DIR"
exec > >(tee "$OUT_DIR/test.log") 2>&1
echo "Output: $OUT_DIR"
"$PYTHON_BIN" -c 'import torch, numpy, pandas, scipy, sklearn; print("Torch:",torch.__version__,"CUDA:",torch.cuda.is_available())'
echo "=== 1/6: 5-fold CV, save models ==="
"$PYTHON_BIN" WDHD02.pyc -d test_data/train.tsv -o "$OUT_DIR/model" --epochs "$EPOCHS" --batch_size 8 --repeats 1 --device "$DEVICE"
echo "=== 2/6: Independent prediction ==="
"$PYTHON_BIN" wdhd.infer.pyc -d test_data/new_genotype.tsv -m "$OUT_DIR/model" -o "$OUT_DIR/prediction.tsv" --trait PY --restore_mean --device "$DEVICE"
echo "=== 3/6: Reordered SNPs ==="
"$PYTHON_BIN" wdhd.infer.pyc -d test_data/new_genotype_reordered.tsv -m "$OUT_DIR/model" -o "$OUT_DIR/prediction_reordered.tsv" --trait PY --restore_mean --device "$DEVICE"
echo "=== 4/6: Centered predictions and historical checkpoints ==="
"$PYTHON_BIN" wdhd.infer.pyc -d test_data/new_genotype.tsv -m "$OUT_DIR/model" -o "$OUT_DIR/prediction_centered.tsv" --trait PY --device "$DEVICE"
mkdir "$OUT_DIR/legacy_model"
for f in "$OUT_DIR/model/"*.pth; do
  ln "$f" "$OUT_DIR/legacy_model/$(basename "$f")"
done
"$PYTHON_BIN" wdhd.infer.pyc -d test_data/new_genotype_reordered.tsv -m "$OUT_DIR/legacy_model" -o "$OUT_DIR/prediction_legacy.tsv" --training_data test_data/train.tsv --trait PY --restore_mean --device "$DEVICE"
echo "=== 5/6: Missing SNP rejection ==="
if "$PYTHON_BIN" wdhd.infer.pyc -d test_data/new_genotype_missing.tsv -m "$OUT_DIR/model" -o "$OUT_DIR/invalid_prediction.tsv" --trait PY --device "$DEVICE" > "$OUT_DIR/missing_snp.log" 2>&1; then
  echo "ERROR: missing SNP unexpectedly accepted"; exit 1
fi
grep -q 'Missing required SNPs' "$OUT_DIR/missing_snp.log"
test ! -e "$OUT_DIR/invalid_prediction.tsv"
echo "=== 6/6: Validate outputs ==="
"$PYTHON_BIN" - "$OUT_DIR" <<'PY'
import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd
p=Path(sys.argv[1])
cv=pd.read_csv(p/'model/PY_deep3_results.csv')
assert len(cv)==5 and set(cv.Fold)==set(range(1,6)), 'CV count'
assert len(list((p/'model').glob('*.pth')))==5, 'model count'
assert (p/'model/PY_model_manifest.json').is_file(), 'manifest missing'
a=pd.read_csv(p/'prediction.tsv',sep='\t')
b=pd.read_csv(p/'prediction_reordered.tsv',sep='\t')
expected=pd.read_csv('test_data/new_genotype.tsv',sep='\t').Sample
assert len(a)==8 and a.Sample.equals(expected) and b.Sample.equals(expected)
assert np.isfinite(a.Predicted).all() and np.isfinite(cv.Best_Valid_Pearson).all()
# Allow tiny floating-point differences across separate GPU executions.
np.testing.assert_allclose(a.Predicted,b.Predicted,rtol=1e-6,atol=1e-6)
c=pd.read_csv(p/'prediction_centered.tsv',sep='\t')
d=pd.read_csv(p/'prediction_legacy.tsv',sep='\t')
assert c.Sample.equals(expected) and d.Sample.equals(expected)
meta=json.loads((p/'model/PY_model_manifest.json').read_text())
train=pd.read_csv('test_data/train.tsv',sep='\t')
np.testing.assert_allclose(meta['phenotype_mean'],train.PY.mean(),rtol=1e-12)
np.testing.assert_allclose(a.Predicted,c.Predicted+meta['phenotype_mean'],rtol=1e-6,atol=2e-6)
np.testing.assert_allclose(a.Predicted,d.Predicted,rtol=1e-6,atol=1e-6)
print('Mean validation Pearson (smoke test only):',cv.Best_Valid_Pearson.mean())
print('ALL CHECKS PASSED: 5 folds, 5 models, 8 predictions, SNP order, mean restoration, legacy loading and missing SNP rejection verified')
PY
