"""Run the evaluation harness.

    python scripts/evaluate.py                        # test set, sample size from settings.yaml
    python scripts/evaluate.py --sample 2000          # bigger LLM sample (cached calls are reused)
    python scripts/evaluate.py --max-new-calls 90     # stop after 90 fresh API calls (daily limits)
    python scripts/evaluate.py --cache-only           # no API calls at all, only cached answers
    python scripts/evaluate.py --skip-llm             # classifier setups + adversarial/resilience only
    python scripts/evaluate.py --dataset my_labeled.csv   # any CSV with id,text,label

If the LLM quota runs out the run stops with a message and keeps everything it already
asked; run the same command again later to resume. Cached answers cost nothing.
"""

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from moderation.classifier import load_model, predict_proba_toxic  # noqa: E402
from moderation.config import ROOT, load_config  # noqa: E402
from moderation.eval_cache import CachingLLMClient  # noqa: E402
from moderation.eval_report import render_report  # noqa: E402
from moderation.eval_runner import EvaluationPaused, estimate_new_calls, run_evaluation, stratified_sample, validate_dataset  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default=None, help="CSV with id,text,label (default: data/processed/test.csv)")
    ap.add_argument("--sample", type=int, default=None, help="comments sent to the LLM setups")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--max-new-calls", type=int, default=None)
    ap.add_argument("--cache-only", action="store_true")
    ap.add_argument("--skip-llm", action="store_true")
    ap.add_argument("--consistency-k", type=int, default=0, help="extra fresh LLM runs per comment (0 = off)")
    ap.add_argument("--consistency-n", type=int, default=30)
    ap.add_argument("--run-name", default="eval")
    ap.add_argument("--no-mlflow", action="store_true")
    a = ap.parse_args()

    load_dotenv(ROOT / ".env")  # reads LLM_API_KEY; the key itself is never printed
    cfg = load_config()
    ev = cfg["evaluation"]
    sample_size = a.sample or ev["llm_sample_size"]
    seed = a.seed if a.seed is not None else ev["sample_seed"]

    path = Path(a.dataset) if a.dataset else ROOT / cfg.get("paths", {}).get("test_csv", "data/processed/test.csv")
    if not path.exists():
        print(f"Dataset not found: {path}. Run scripts/prepare_data.py first.")
        return 1
    df = validate_dataset(pd.read_csv(path))
    model, meta = load_model(ROOT / cfg["paths"]["model_dir"])

    client = None
    if not a.skip_llm:
        inner = None
        if not a.cache_only:
            from moderation.llm_factory import build_client

            try:
                inner = build_client(cfg)
            except Exception as exc:  # missing key etc.
                print(f"Cannot create the LLM client: {exc}\nUse --cache-only or --skip-llm, or fix your .env.")
                return 1
        client = CachingLLMClient(
            inner, ROOT / ev["cache_dir"], cfg["llm"]["model"], max_new_calls=a.max_new_calls,
            max_consecutive_failures=ev["max_consecutive_llm_failures"],
        )
        sample = stratified_sample(df, sample_size, seed)
        need = estimate_new_calls(sample, client)
        print(f"LLM sample: {len(sample)} comments. At most {need} new API calls needed (the rest are cached).")

    run_id = f"{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}_{a.run_name}"
    out_dir = ROOT / ev["results_dir"] / run_id
    try:
        res = run_evaluation(
            cfg, df, lambda t: predict_proba_toxic(model, [t])[0], lambda ts: predict_proba_toxic(model, ts),
            client, out_dir, sample_size=sample_size, seed=seed, skip_llm=a.skip_llm,
            model_version=meta["model_version"], dataset_name=path.name,
            consistency_k=a.consistency_k, consistency_n=a.consistency_n,
        )
    except EvaluationPaused as exc:
        print(f"\nEvaluation paused: {exc.reason}\nNothing is lost: every answer so far is cached. Run the same command again later to continue.")
        return 2

    (out_dir / "results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    (out_dir / "report.md").write_text(render_report(res), encoding="utf-8")
    print(f"\nDone. Results in {out_dir}\n  report.md   the readable report\n  results.json  all numbers\n  per_comment.csv  one row per comment and setup (no text)")
    for name, s in res["setups"].items():
        q = s["quality"]
        print(f"  {name:22s} acc={q['accuracy']} prec={q['precision']} rec={q['recall']} f1={q['f1']} coverage={q['coverage']}")

    if not a.no_mlflow:
        try:
            import mlflow

            mlflow.set_tracking_uri("sqlite:///mlflow.db")
            mlflow.set_experiment("comment-moderation-eval")
            with mlflow.start_run(run_name=run_id):
                for name, s in res["setups"].items():
                    for k in ("accuracy", "precision", "recall", "f1", "coverage"):
                        if s["quality"].get(k) is not None:
                            mlflow.log_metric(f"{name}_{k}", s["quality"][k])
                    op = s["operational"]
                    for k in ("cost_usd_per_1000_comments", "llm_rate"):
                        if op.get(k) is not None:
                            mlflow.log_metric(f"{name}_{k}", op[k])
                    if op["latency_s"]["mean"] is not None:
                        mlflow.log_metric(f"{name}_latency_mean_s", op["latency_s"]["mean"])
                mlflow.log_artifact(str(out_dir / "report.md"))
        except Exception as exc:
            print(f"(MLflow logging skipped: {type(exc).__name__})")
    return 0


if __name__ == "__main__":
    sys.exit(main())