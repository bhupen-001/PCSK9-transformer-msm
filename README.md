# Transformer-augmented Markov state models: PCSK9–Pep2-8 recognition

A decoder-only (GPT-style) transformer is trained on discretised molecular-dynamics
trajectories of the PCSK9–Pep2-8 system, i.e. sequences of Markov-state labels. The trained
model generates new state trajectories autoregressively, each seeded with the first
`block_size` states of a real trajectory.

## Repository layout

```
.
├── transformer_msm/
│   ├── __init__.py
│   └── model.py                          # GPT: attention heads, blocks, generate(), checkpoint I/O
├── notebooks/
│   ├── 01_train_model.ipynb              # 70/15/15 split by trajectory, training, test loss
│   └── 02_generate_trajectories.ipynb    # autoregressive generation from the best checkpoint
├── scripts/
│   └── convert_legacy_checkpoint.py      # old whole-model .pkl  ->  new .pt checkpoint
├── requirements.txt
├── LICENSE
└── README.md
```

## Installation

```bash
git clone https://github.com/bhupen-001/pcsk9-transformer-msm.git
cd pcsk9-transformer-msm
conda create -n tmsm python=3.10 -y
conda activate tmsm
pip install -r requirements.txt
```

## Data

The input is a pickled Python list of 1-D integer arrays, one per MD trajectory, where each
entry is the state label (`0 … n_states-1`) of that frame. Both notebooks have a `DATA_PATH`
variable in their configuration cell (default `/path/to/pcsk9_gmm_nstates_{n_states}.pkl`);
point it to your file. The data themselves are not included in this repository.

## Usage

Run the notebooks from the `notebooks/` directory (they add the repo root to `sys.path`).

### 1. Train — `notebooks/01_train_model.ipynb`

* drops trajectories shorter than `block_size + 1` frames;
* splits the rest 70/15/15 into train/val/test **by trajectory** (seed 42) and saves the
  splits to `SPLITS/`;
* trains the GPT, evaluating every `eval_interval` steps on `eval_iters` random batches;
* saves the checkpoint with the lowest validation loss to
  `checkpoints/pcsk9_gpt_best_{n_states}_state.pt`;
* reports the loss on the held-out test trajectories and saves the loss curves to `figures/`.

### 2. Generate — `notebooks/02_generate_trajectories.ipynb`

For each trajectory longer than `block_size`, the model is seeded with its first `block_size`
states and generates `length_factor × len(trajectory)` new states (the seed is not included in
the output). Set `SPLIT = "test"` to seed only from held-out trajectories. Output goes to
`generated/`, with the state populations printed for each `length_factor`.

## Default hyperparameters

| Parameter | Value |
|---|---|
| `n_states` (vocabulary) | 6 |
| `block_size` (context) | 256 |
| `n_embd` / `n_head` / `n_layer` | 480 / 8 / 8 |
| `dropout` | 0.2 |
| batch size / iterations / learning rate (AdamW) | 64 / 10 000 / 1e-4 |


## Notebook outputs

The notebooks ship with the outputs of the original run (399 trajectories; 278/59/61 split;
generated state populations for `length_factor = 1.0`). They were produced *before* the dropout
fix, so re-run the notebooks to refresh the training curves and any downstream numbers.

## Caveats

* MSM state sequences are strongly persistent, so a low cross-entropy is largely
  "stay in the current state". Compare against a copy-previous-state baseline or the
  empirical transition matrix.
* `SPLIT = "all"` in the generation notebook seeds from trajectories the model was trained on;
  use `"test"` for held-out evaluation.

## License

MIT — see `LICENSE`.
