"""User-facing commands for model evaluation and numbered pipeline sections.

Examples:
  python code-section/run_sections.py --evaluate neural --output outputs/neural
  python code-section/run_sections.py --evaluate ablations --folds 2 --epochs 2
  python code-section/run_sections.py --through 5

Use ``--evaluate`` to train and score models. Use ``--through`` (or no action)
to import the numbered notebook-style sections without starting model evaluation.

AI ASSISTANCE: Wrote parser structure to give more freedom in testing, original version was hard coded to
a set amount of folds, epochs, and bootstrap samples withing the codebase itself.

IMPORTANT: terminal command used to run the most recent version of the model and product outputs:
python code-section/run_sections.py --evaluate ablations --folds 5 --seeds 3 --epochs 200 --bootstrap 500 --output outputs/all_ablations
"""

import argparse
from importlib import import_module
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument(
        "--evaluate", choices=["neural", "head-comparison", "ablations", "all-combine-scores", "college-production"],
        help="Run a neural comparison, pooling sweep, or added-feature experiment.")
    sections = sorted(path.stem for path in Path(__file__).parent.glob('*.py')
                      if path.stem[:2].isdigit())
    actions.add_argument("--through", type=int, choices=range(1, 12),
                        help="Import numbered sections through this number without training.")
    parser.add_argument("--output", type=Path,
                        help="New output directory (default: outputs/evaluation).")
    parser.add_argument("--folds", type=int, help="Number of shuffled folds in kfold mode.")
    parser.add_argument("--epochs", type=int, help="Maximum training epochs per model.")
    parser.add_argument("--seeds", type=int, help="Training seeds per model and fold.")
    parser.add_argument("--bootstrap", type=int, help="Player bootstrap samples (default: 500).")
    parser.add_argument("--min-routes", type=int, help="Minimum rookie separation observations.")
    parser.add_argument("--target", choices=["empirical-bayes"],
                        help="Separation target (default: empirical-bayes).")
    parser.add_argument("--min-route-reps", type=int, help="Minimum Combine route reps per player.")
    parser.add_argument("--prior-routes", type=int, help="Context reference route prior (default: 100).")
    parser.add_argument("--prior-players", type=int, help="Context reference player prior (default: 15).")
    parser.add_argument("--timesteps", type=int, help="Resampled timesteps per Combine rep.")
    parser.add_argument("--require-all-families", action="store_true",
                        help="Use only players with every Combine drill family.")
    args = parser.parse_args(argv)

    if args.evaluate:
        # Keep CLI defaults here; evaluation.py exposes the reusable run function.
        setup = import_module("01setup")
        import torch
        from evaluation import run_evaluation

        folds = args.folds if args.folds is not None else setup.CFG["n_folds"]
        epochs = args.epochs if args.epochs is not None else setup.CFG["epochs"]
        seeds = args.seeds if args.seeds is not None else setup.CFG["n_seeds"]
        main_model = args.evaluate in ("neural", "head-comparison")
        default_min_routes = setup.MIN_ROUTES if main_model or args.evaluate == "ablations" else 20
        min_routes = args.min_routes if args.min_routes is not None else default_min_routes
        min_route_reps = (args.min_route_reps if args.min_route_reps is not None
                          else setup.MIN_ROUTE_REPS)
        prior_routes = args.prior_routes if args.prior_routes is not None else 100
        prior_players = args.prior_players if args.prior_players is not None else 15
        timesteps = args.timesteps if args.timesteps is not None else setup.CFG["T"]
        bootstrap = args.bootstrap if args.bootstrap is not None else 500
        output = args.output or Path(__file__).resolve().parents[1] / "outputs" / "evaluation"

        if min(epochs, seeds, min_routes, min_route_reps, prior_routes, prior_players) < 1:
            parser.error("epochs, seeds, thresholds and context priors must be positive")
        if bootstrap < 0:
            parser.error("bootstrap must be nonnegative")

        cfg = {
            **setup.CFG,
            "epochs": epochs,
            "n_seeds": seeds,
            "n_folds": folds,
            "min_routes_per_family": min_routes,
            "min_reps_per_player": min_route_reps,
            "prior_routes": prior_routes,
            "prior_players": prior_players,
            "T": timesteps,
            "require_all_families": args.require_all_families,
        }
        # Avoid CPU thread oversubscription for these small LSTMs.
        torch.set_num_threads(1)
        return run_evaluation(
            cfg, output, ablations=args.evaluate == "ablations", n_boot=bootstrap,
            all_combine_scores=args.evaluate == "all-combine-scores",
            college_production=args.evaluate == "college-production",
            head_comparison=args.evaluate == "head-comparison")

    model_options = (
        args.output, args.folds, args.epochs, args.seeds, args.bootstrap,
        args.min_routes, args.min_route_reps, args.prior_routes, args.prior_players,
        args.timesteps, args.target,
    )
    if any(value is not None for value in model_options) or args.require_all_families:
        parser.error("Modeling options require --evaluate")
    for section in sections:
        if args.through is None or int(section[:2]) <= args.through:
            import_module(section)


if __name__ == "__main__":
    main()
