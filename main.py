from __future__ import annotations

import argparse
import json
from pathlib import Path

from ics.utils import make_run_dir, set_global_seed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="ICS (Invariant Causal Solver) v0.1")
    parser.add_argument("--n-samples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)

    parser.add_argument("--epochs", type=int, default=2000)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--lambda-reg", type=float, default=0.05)
    parser.add_argument("--log-every", type=int, default=500)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])

    parser.add_argument("--gate-threshold", type=float, default=0.1)

    parser.add_argument("--pysr-iterations", type=int, default=50)
    parser.add_argument("--pysr-parsimony", type=float, default=0.0)
    parser.add_argument("--pysr-verbosity", type=int, default=1)
    parser.add_argument("--skip-sr", action="store_true", help="Skip PySR (Module 2&3).")

    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument(
        "--julia-project-dir",
        type=Path,
        default=Path("outputs") / "julia_env",
        help="Writable Julia project dir for juliapkg (avoid PermissionError).",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if not args.skip_sr:
        from ics.symbolic_scientist import warmup_pysr

        warmup_pysr(args.julia_project_dir)

    import numpy as np
    import torch

    from ics.data_generator import generate_data
    from ics.deductor import predict_new_environment
    from ics.neural_filter import FeatureGate, train_filter
    from ics.symbolic_scientist import discover_formula

    set_global_seed(args.seed)

    run_dir = make_run_dir(args.output_dir, args.run_name)
    (run_dir / "config.json").write_text(
        json.dumps({k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, indent=2),
        encoding="utf-8",
    )

    print("正在生成混合噪音的数据...")
    X_train, y_train = generate_data(n_samples=args.n_samples, mode="train", seed=args.seed)

    print("正在启动 STG 模块清洗噪音...")
    gate_model = FeatureGate(input_dim=X_train.shape[1])
    gate_logits = train_filter(
        gate_model,
        X_train,
        y_train,
        epochs=args.epochs,
        lr=args.lr,
        lambda_reg=args.lambda_reg,
        log_every=args.log_every,
        device=args.device,
    )

    gates = torch.sigmoid(gate_logits).cpu().numpy()
    active_indices = np.where(gates > args.gate_threshold)[0]
    gates_payload = {
        "gate_logits": gate_logits.detach().cpu().tolist(),
        "gates_sigmoid": gates.tolist(),
        "threshold": args.gate_threshold,
        "active_indices": active_indices.tolist(),
    }
    (run_dir / "gates.json").write_text(json.dumps(gates_payload, indent=2), encoding="utf-8")

    if args.skip_sr:
        print("已跳过 Module 2&3（PySR）。")
        return 0

    print("正在进行符号回归分析...")
    pysr_output_dir = run_dir / "pysr"
    sr_model, clean_indices = discover_formula(
        X_train,
        y_train,
        gate_logits=gate_logits,
        threshold=args.gate_threshold,
        niterations=args.pysr_iterations,
        parsimony=args.pysr_parsimony,
        verbosity=args.pysr_verbosity,
        output_directory=pysr_output_dir,
        julia_project_dir=args.julia_project_dir,
        random_state=args.seed,
    )

    best_formula = str(sr_model.sympy())
    (run_dir / "best_formula.txt").write_text(best_formula, encoding="utf-8")
    (run_dir / "best_formula_latex.txt").write_text(sr_model.latex(), encoding="utf-8")

    predict_new_environment(sr_model, clean_indices, seed=args.seed)
    print(f"\n运行输出目录: {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
