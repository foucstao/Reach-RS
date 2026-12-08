# Reach-RS

This anonymous supplementary package contains the TD3 and PPO implementations of Reach-RS.

## Installation

```bash
conda env create -f environment.yaml
conda activate reach-rs
pip install -e .
```

## Training

```bash
python scripts/train_td3.py --env-name SafetyPointButton1Gymnasium-v0 --cost-limit 10 --alpha 0.5
python scripts/train_ppo.py --env-name SafetyPointButton1Gymnasium-v0 --cost-limit 10 --alpha 0.5
```

The two algorithm configurations are stored in `hyper_params/td3.yaml` and `hyper_params/ppo.yaml`. Training outputs are written to `outputs/` by default.
