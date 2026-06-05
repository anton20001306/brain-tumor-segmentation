import argparse
import importlib.util
from pathlib import Path


def load_pipeline_module():
    file_path = Path(__file__).parent / "5.py"
    spec = importlib.util.spec_from_file_location("pipeline5", file_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser(description="Run brain tumor segmentation experiments from 5.py")
    parser.add_argument("--mode", choices=["optuna", "pipeline", "ablations", "postprocess", "full"], default="full")
    args = parser.parse_args()

    m = load_pipeline_module()
    m.set_seed(m.CFG.SEED)
    m.make_dirs()
    df = m.build_dataset_table()
    df_cv = m.try_load_cvind(df)
    if df_cv is None:
        df_cv = m.create_patientwise_folds(df, num_folds=m.CFG.NUM_FOLDS)
    df = df_cv.copy()
    fold_ids = list(range(1, m.CFG.NUM_FOLDS + 1)) if m.CFG.RUN_FULL_5_FOLD else [1]

    if args.mode in ["optuna", "full"]:
        m.run_optuna_search(df)

    if args.mode in ["pipeline", "full"]:
        best_hp_df = m.tune_architecture_hyperparameters(df)
        pipeline_summary = m.run_pipeline_search(df, fold_ids, best_hp_df)
        m.run_pipeline_ablation(pipeline_summary)

    if args.mode in ["ablations", "full"]:
        m.run_architecture_component_ablation(df, fold_ids)

    if args.mode in ["postprocess", "full"]:
        m.run_postprocess_ablation(df, fold_ids)


if __name__ == "__main__":
    main()
