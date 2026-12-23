# Multimodal sentiment analysis with target-guided reconstruction

Download [Multiscale-MSA.zip](./Multiscale-MSA.zip), extract it, and run all commands from the folder containing run.py. The archive includes model sources, dataset configurations, split preparation, training, evaluation and AUILC aggregation. Dataset files, BERT weights and trained checkpoints are not bundled. The experiments used Python 3.8.20, PyTorch 1.13.1 and CUDA 11.7.

```bash
python -m pip install -r requirements.txt
```

## Prepare the data

Use the unaligned feature files for the selected dataset. Only load trusted pickle files. Place the local BERT files (`config.json`, `vocab.txt`, `pytorch_model.bin`) in `pretrained_model/bert_en/` for English BERT base uncased or `pretrained_model/bert_cn/` for Chinese BERT base.

```bash
python prepare.py mosi --features data/MOSI/unaligned_50.pkl --labels data/MOSI/MOSI-label.csv
python prepare.py mosei --features data/MOSEI/unaligned_50.pkl --labels data/MOSEI/MOSEI-label.csv
python prepare.py sims --features data/SIMS/unaligned_39.pkl
```

Run the command for the dataset of interest. The script preserves the original train, validation and test partitions and order. It writes clip IDs to `splits/` and features to `cache/`. Add `--splits-only` to generate the ID lists alone.

## Train and evaluate

```bash
python run.py train mosei --rate 0.5 --seed 111
python run.py evaluate mosei --rate 0.5 --seed 111
```

Choose `mosi`, `mosei` or `sims`, a missing rate from 0.0 to 1.0 in steps of 0.1, and seed 111, 1111 or 11111. Each run trains independently. The training script selects the checkpoint with the lowest validation MAE and evaluates it on the test split. The second command reloads that checkpoint and writes predictions and metrics under `runs/mosei/p0.5/s111/evaluation/`. To evaluate a separate trusted checkpoint, use `--checkpoint PATH` with the matching dataset, rate and seed. Use a fresh `--output` directory to repeat training.

The implementation builds on [TFR-Net](https://github.com/thuiar/TFR-Net). The inherited module name is retained for checkpoint compatibility. See [LICENSE](LICENSE).

## Aggregate test metrics

After training all eleven rates for each selected seed, run `python auilc.py mosei --seeds 111 1111 11111`. Substitute `mosi` or `sims` as needed. Specify only the seeds used for that experiment. Add `--evaluation` to aggregate the separate evaluation outputs. The script averages scores over seeds at each rate, then integrates the means by the trapezoidal rule from 0.0 to 1.0. It reports accuracies and support-weighted F1 in percentage points and keeps MAE and correlation in their original units. Missing results and undefined correlations stop aggregation.

To reproduce the alignment and reconstruction ablations, use a separate working copy for each configuration. In the dataset JSON, set `disable_alignment` to `true` for no semantic alignment, `without_generator` to `true` for no reconstruction, or both to `true` for the joint ablation. Whenever reconstruction is disabled, also set `reconstruction` to `"none"` to skip attention gradient checks in run.py. Use separate output directories. With alignment disabled, each sequence retains its 30 unimodal channels and 60 zero channels. The reconstruction queries use the target sequence, and keys and values use all three sequences concatenated in time.
