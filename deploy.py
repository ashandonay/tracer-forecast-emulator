"""Promote a trained MLflow run to the deployed model that production loads.

Training and deployment are separate decisions. `train.py` produces a run; this
script decides which run goes live. They used to be one step, which meant every
experiment overwrote `models/` -- the deploy path derives from `--data-dir` alone,
so it carries no architecture, seed or schedule, and two runs on the same data
silently clobbered each other. One BAO campaign left 60 stray deploy directories
against 2 real ones, and a 200-epoch smoke test destroyed a deployed emulator.

Separating them also buys things the coupled version could not do:

  * Deploy a run trained days ago, without retraining it.
  * Record WHERE a deployed model came from. The deployed payload gets
    `deployed_from_run_id`, the source experiment and the deploy time, so
    `models/` stops being a directory of anonymous files.
  * Deploy a whole experiment at once -- one run per tracer is exactly how the
    six-tracer BAO sets are trained.

Usage:
    # everything in an experiment (one run per tracer bin)
    python deploy.py --mlflow-exp bao_base_config_v6_hrdrag_scaled

    # a single run
    python deploy.py --run-id 1095463eb6dd4c2b8c103822f248d35f

    # see what would happen
    python deploy.py --mlflow-exp bao_base_config_v6_hrdrag_scaled --dry-run
"""
import argparse
import os
import shutil
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from util import (  # noqa: E402
    deploy_checkpoint_path,
    get_default_save_path,
    mlflow_tracking_dir,
    mlflow_tracking_uri,
)

REQUIRED = ("analysis", "data_release", "cosmo_model", "quantity", "data_dir",
            "tracer_bin")


def _artifact(analysis, experiment_id, run_id):
    return os.path.join(mlflow_tracking_dir(analysis), experiment_id, run_id,
                        "artifacts", "checkpoints", "model_best.pt")


def _resolve(runs, allow_multi):
    """One run per tracer bin, or an explicit error naming the ambiguity.

    Deliberately does NOT pick the best run by metric when several share a tracer.
    Choosing the best of N seeds by its test score is selection on the test set:
    the deployed model then looks better than it is, by roughly the seed scatter.
    Disambiguate by naming the run instead.
    """
    by_tracer = {}
    for r in runs:
        by_tracer.setdefault(r.data.params.get("tracer_bin"), []).append(r)
    out, bad = {}, []
    for tb, rs in sorted(by_tracer.items()):
        if len(rs) == 1 or allow_multi:
            out[tb] = sorted(rs, key=lambda r: r.info.start_time)[-1]
            if len(rs) > 1:
                print(f"  [{tb}] {len(rs)} runs; --allow-multi picked the most "
                      f"recent ({out[tb].info.run_id[:8]})")
        else:
            bad.append((tb, rs))
    if bad:
        for tb, rs in bad:
            print(f"ambiguous: tracer {tb} has {len(rs)} runs:", file=sys.stderr)
            for r in sorted(rs, key=lambda r: r.info.start_time):
                p = r.data.params
                print(f"    {r.info.run_id}  seed={p.get('seed')} "
                      f"dim={p.get('hidden_dim')} epochs={p.get('epochs')}",
                      file=sys.stderr)
        raise SystemExit(
            "Refusing to guess. Deploy the runs you mean with --run-id, or pass "
            "--allow-multi to take the most recent per tracer.\n"
            "NB picking the best-scoring seed would be selection on the test split, "
            "so it is not offered.")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mlflow-exp", help="Deploy every run in this MLflow experiment.")
    ap.add_argument("--run-id", nargs="+", default=[], help="Deploy these runs.")
    ap.add_argument("--analysis", default="bao",
                    help="Tracking URI to search (bao|shapefit). Runs also record "
                         "their own analysis, which is what the path uses.")
    ap.add_argument("--allow-multi", action="store_true",
                    help="If a tracer has several runs, take the most recent instead "
                         "of refusing. Does NOT pick the best-scoring one -- see the "
                         "note in _resolve.")
    ap.add_argument("--dry-run", action="store_true",
                    help="Print what would be written and exit.")
    args = ap.parse_args()
    if not args.mlflow_exp and not args.run_id:
        raise SystemExit("give --mlflow-exp or --run-id")

    import mlflow

    mlflow.set_tracking_uri(mlflow_tracking_uri(args.analysis))
    runs, exp_of = [], {}
    if args.mlflow_exp:
        exps = [e for e in mlflow.search_experiments() if e.name == args.mlflow_exp]
        if not exps:
            raise SystemExit(f"no MLflow experiment named {args.mlflow_exp!r}")
        for e in exps:
            for r in mlflow.search_runs(experiment_ids=[e.experiment_id],
                                        output_format="list"):
                runs.append(r)
                exp_of[r.info.run_id] = e
    for rid in args.run_id:
        r = mlflow.get_run(rid)
        runs.append(r)
        exp_of[rid] = mlflow.get_experiment(r.info.experiment_id)

    live = [r for r in runs if r.info.status != "FINISHED"]
    if live:
        raise SystemExit(f"{len(live)} run(s) are not FINISHED; refusing to deploy "
                         f"a partial model: "
                         f"{', '.join(r.info.run_id[:8] for r in live)}")

    chosen = _resolve(runs, args.allow_multi)
    plan = []
    for tb, r in chosen.items():
        p = r.data.params
        missing = [k for k in REQUIRED if not p.get(k)]
        if missing:
            raise SystemExit(f"run {r.info.run_id[:8]} is missing params {missing}; "
                             f"cannot resolve a deploy path from it")
        src = _artifact(p["analysis"], exp_of[r.info.run_id].experiment_id,
                        r.info.run_id)
        if not os.path.exists(src):
            raise SystemExit(f"run {r.info.run_id[:8]} has no "
                             f"artifacts/checkpoints/model_best.pt at {src}")
        data_path = os.path.join(
            get_default_save_path(analysis=p["analysis"], quantity=p["quantity"],
                                  cosmo_model=p["cosmo_model"],
                                  data_release=p["data_release"]),
            p["data_dir"])
        dst = deploy_checkpoint_path(data_path, p["analysis"], tb)
        if dst is None:
            raise SystemExit(f"could not resolve a deploy path for {tb} from "
                             f"{data_path!r}")
        plan.append((tb, r, src, dst))

    w = max(len(tb) for tb, *_ in plan)
    for tb, r, src, dst in plan:
        p = r.data.params
        print(f"  {tb:<{w}}  run {r.info.run_id[:8]}  "
              f"{p.get('hidden_dim')},{p.get('n_hidden')},{p.get('expand')} "
              f"seed={p.get('seed')} epochs={p.get('epochs')}")
        print(f"  {'':<{w}}  -> {dst}"
              + ("   (OVERWRITES)" if os.path.exists(dst) else "   (new)"))
    if args.dry_run:
        print("\n--dry-run: nothing written.")
        return

    import torch

    for tb, r, src, dst in plan:
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        ckpt = torch.load(src, map_location="cpu", weights_only=False)
        # Stamp provenance INTO the deployed file. Without this, models/ is a
        # directory of anonymous checkpoints named after their training data, and
        # tracing one back to the run that made it is guesswork.
        ckpt["deployed_from_run_id"] = r.info.run_id
        ckpt["deployed_from_experiment"] = exp_of[r.info.run_id].name
        ckpt["deployed_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        tmp = dst + ".tmp"
        torch.save(ckpt, tmp)
        shutil.move(tmp, dst)   # atomic: a crash mid-write cannot leave a partial live model
        print(f"deployed {tb} -> {dst}")
    print(f"\n{len(plan)} model(s) deployed.")


if __name__ == "__main__":
    main()
