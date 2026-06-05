# Brain Tumor Segmentation Mini Project

This repo contains an advanced research pipeline in `5.py` for brain tumor segmentation on the Cheng Figshare dataset.

## Quick start

```bash
# activate your venv
source "./computer visison minin project/bin/activate"

# run the full pipeline
python ./5.py
```

## New research features

- Composite architecture search with tokens: `+trans`, `+skiptrans`, `+se`, `+cbam`, `+att`, `+res`, `+ms`, `+ds`
- Optuna search with pruning
- Pipeline search across preprocessing, loss, FCM and architecture
- Architecture + pipeline + postprocessing ablation studies

## Experiment runner

```bash
python ./run_experiments.py --mode optuna
python ./run_experiments.py --mode pipeline
python ./run_experiments.py --mode ablations
python ./run_experiments.py --mode postprocess
```

## Results layout

All results are saved under:

- `results/results_arch_combo_v2/`
- `results/results_arch_combo_v2/11_pipeline_search/`
- `results/results_arch_combo_v2/12_architecture_ablation/`
- `results/results_arch_combo_v2/13_pipeline_ablation/`
- `results/results_arch_combo_v2/14_postprocess_ablation/`
- `results/results_arch_combo_v2/15_optuna_search/`

## Notes

- For quick tests: set `CFG.FAST_DEBUG_MODE=True` and `CFG.RUN_FULL_5_FOLD=False` in `5.py`.
- For large searches, reduce `PIPELINE_SEARCH_MAX_COMBOS` and `OPTUNA_TRIALS`.
