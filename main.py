"""Execute or continue a plant-wide surrogate study."""
from pathlib import Path
import argparse
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_path", nargs="?", type=Path,
                        help="Continue an existing run using its frozen configuration.")
    continuation = parser.add_mutually_exclusive_group()
    continuation.add_argument("--resume-run", type=Path, default=None,
                              help="Continue an existing run in its original results folder.")
    continuation.add_argument("--inspect-run", type=Path, default=None,
                              help="Print the existing run's completion inventory as JSON without executing it.")
    parser.add_argument("--profile", choices=["full", "smoke"], default=None)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--workers", type=int, default=None,
                        help="Total process budget (positive integer, or -1 for all available CPUs).")
    parser.add_argument("--fold-workers", type=int, default=None,
                        help="Maximum workers for independent outer-fold contexts.")
    parser.add_argument("--model-workers", type=int, default=None,
                        help="Maximum workers for independent model/fold fits and evaluations.")
    parser.add_argument("--inner-workers", type=int, default=None,
                        help="Maximum inner-CV workers when no outer pool is active.")
    parser.add_argument("--projection-workers", type=int, default=None,
                        help="Maximum prediction-row workers when no outer pool is active.")
    parser.add_argument("--output-workers", type=int, default=None,
                        help="Maximum independent regression-output workers when no outer pool is active.")
    datasets = parser.add_mutually_exclusive_group()
    datasets.add_argument("--validation-reference", type=Path, default=None,
                          help="Reuse an audited dataset only for the scientifically ineligible smoke profile.")
    datasets.add_argument("--reuse-run", type=Path, default=None,
                          help="Reuse complete compatible datasets from this prior run folder; generate missing regimes.")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--skip-optuna", "--no-optuna", dest="optimize_hyperparameters", action="store_false",
                           help="Use fixed reference-article/source hyperparameters without Optuna searches.")
    selection.add_argument("--use-optuna", dest="optimize_hyperparameters", action="store_true",
                           help="Enable Optuna searches, overriding the study configuration.")
    parser.set_defaults(optimize_hyperparameters=None)
    args = parser.parse_args()
    worker_overrides = {name: getattr(args, name) for name in
                        ("workers", "fold_workers", "model_workers", "inner_workers",
                         "projection_workers", "output_workers")
                        if getattr(args, name) is not None}
    if args.run_path is not None and (args.resume_run is not None or args.inspect_run is not None):
        parser.error("Provide the run path once: positionally, with --resume-run, or with --inspect-run.")
    existing_run = args.run_path or args.resume_run or args.inspect_run
    if existing_run is not None:
        incompatible = [flag for flag, value in (
            ("--config", args.config), ("--profile", args.profile),
            ("--skip-optuna/--use-optuna", args.optimize_hyperparameters),
            ("--reuse-run", args.reuse_run), ("--validation-reference", args.validation_reference),
        ) if value is not None]
        if incompatible:
            parser.error("Existing runs use their frozen configuration; cannot combine with "
                         + ", ".join(incompatible) + ".")
        if args.inspect_run is not None and worker_overrides:
            parser.error("Worker overrides apply to execution and cannot be combined with --inspect-run.")
        from extended_icsor.workflow import resume_run
        if args.inspect_run is not None:
            inventory = resume_run(existing_run.resolve(), inspect_only=True)
            print(json.dumps(inventory, indent=2, sort_keys=True), flush=True)
        else:
            destination = resume_run(existing_run.resolve(), worker_overrides=worker_overrides or None)
            print(f"Completed: {destination}", flush=True)
        return
    from extended_icsor.configuration import load_study
    from extended_icsor.workflow import run
    config = load_study(args.config, args.profile, optimize_hyperparameters=args.optimize_hyperparameters)
    if worker_overrides:
        from extended_icsor.parallel import configure_execution
        configure_execution(config, worker_overrides)
    if args.reuse_run is not None:
        config["reuse_run"] = str(args.reuse_run.resolve())
    destination = run(config, reference=args.validation_reference)
    print(f"Completed: {destination}", flush=True)


if __name__ == "__main__":
    main()
