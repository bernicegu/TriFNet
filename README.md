# TriFNet

Triple-Branch Fusion Network (TriFNet) for wheat genotype-to-phenotype prediction.

## Files and environment

- `WDHD02.pyc`: model training and cross-validation.
- `wdhd.infer.pyc`: independent prediction using trained models.

Python 3.10 and PyTorch 2.4.x are recommended. For numerical reproducibility, use the same software environment and experimental settings as in the original experiments. This release contains Python 3.10 bytecode.

## Quick test

The synthetic test dataset contains 40 training samples, 24 SNPs, and 8 independent prediction samples.

```bash
sha256sum -c SHA256SUMS
bash run_quick_test.sh
```

Run in the background:

```bash
nohup bash run_quick_test.sh > test.log 2>&1 &
```

GPU (optional):

```bash
DEVICE=cuda:0 bash run_quick_test.sh
```

By default, the test uses the CPU, five-fold cross-validation with one repeat, two epochs per fold, and a batch size of 8. This synthetic test verifies program functionality rather than scientific prediction accuracy.

## Model training

```bash
python WDHD02.pyc -d train.tsv -o outputs/PY --epochs 50 --batch_size 32 --lr 0.0001 --repeats 20
```

Five-fold cross-validation is used, with a data-splitting random seed of 234. The example uses the default 50 epochs; use the original experimental settings when reproducing published results. The split seed does not fix all training randomness.

## Independent prediction

```bash
python wdhd.infer.pyc -d new.tsv -m outputs/PY -o predicted.tsv --trait PY
```

The `-m` parameter specifies the directory containing the trained models and model manifest. Predictions are centered by default. Add `--restore_mean` to restore predictions to the original phenotypic scale.

For historical checkpoints without a model manifest, supply the exact original training file using `--training_data exact_original_training.tsv`.

Ensure that SNP genotype coding and allele orientation are consistent with the training data.
