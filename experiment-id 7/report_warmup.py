"""Summarize the three paired full-data MNIST runs without selecting settings on test data."""
import json
from math import sqrt
from pathlib import Path
from statistics import mean, stdev


HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results" / "full_warmup20"
METHODS = {
    "direct": "Direct decoder",
    "dice80": "Dice β = 80",
    "dice_tuned": "Validation-tuned Dice",
    "nearest": "Nearest Dice key",
    "simplex_logits": "Raw-logit matrix simplex",
    "simplex_sigmoid": "Sigmoid matrix simplex",
    "simplex_dice_kernel": "Dice-kernel matrix simplex",
    "dice_anchored": "Dice-anchored matrix simplex",
    "matrix_keys_initial": "Matrix key-learning control",
    "matrix_keys_learned": "Matrix with learned keys",
    "local_affine": "Local affine matrix",
    "learned_simplex": "Learned convex routing matrix",
    "residual_gass": "Residual ridge, GASS keys",
    "residual_random": "Residual ridge, random landmarks",
}


def paired_interval(deltas):
    if len(deltas) != 3:
        raise ValueError("The planned seed-level interval uses three paired runs.")
    m = mean(deltas)
    half = 4.30265273 * stdev(deltas) / sqrt(3)
    return m, m - half, m + half


def interval_text(deltas):
    m, lo, hi = paired_interval(deltas)
    return f"{m:+.5f} [{lo:+.5f}, {hi:+.5f}]"


def make_report(runs):
    if [r["seed"] for r in runs] != [0, 1, 2]:
        raise ValueError("Use the complete paired seeds 0, 1 and 2.")
    for r in runs:
        if (r["train_count"], r["validation_count"], r["test_count"]) != (55000, 5000, 10000):
            raise ValueError("The stored results are from a different split.")
        if (len(r["history"]) != 20 or r["history"][0]["slots"] != 20 or r["history"][0]["writes"]
                or any(h["writes"] != 430 for h in r["history"][1:])):
            raise ValueError("Incomplete warm-up training history.")
        if any(set(metrics) != set(METHODS) for metrics in r["conditions"].values()):
            raise ValueError("Missing reader results.")

    primary = [r["conditions"]["gaussian30"] for r in runs]
    def deltas(candidate, reference, metric="kl"):
        return [x[candidate][metric] - x[reference][metric] for x in primary]
    def average(reader, metric):
        return mean(x[reader][metric] for x in primary)
    wins = sum(d < 0 for d in deltas("matrix_keys_learned", "dice80"))
    win_text = "all three seeds" if wins == 3 else f"{wins} of three seeds"
    lines = ["# Full warm-up MNIST matrix retrieval results", "",
             f"Learning the keys through the matrix reader reached mean noisy retrieval KL **{average('matrix_keys_learned', 'kl'):.5f}**. "
             f"The identical frozen-key reader reached {average('matrix_keys_initial', 'kl'):.5f}, the user's Dice β = 80 "
             f"reader reached {average('dice80', 'kl'):.5f}, and the direct decoder reached {average('direct', 'kl'):.5f}. "
             f"The learned-key reader beat Dice on KL in {win_text}.", "",
             "Three independent CUDA runs each trained for 20 epochs on 55,000 MNIST images. Epoch 1 trained the "
             "autoencoder and initialized 20 slots from the 256-image window. Each bank received 8,170 minibatch "
             "write calls over the following 19 epochs. Reader selection used 5,000 separate validation images. "
             "Each test condition used all 10,000 official test images. The earlier pilot used random initialization, "
             "4,096 training images, 12 epochs and paired noisy-to-clean bank writes. The within-run comparisons "
             "here isolate reader changes on the full clean-trained banks. [Training flags, method definitions and evaluation protocol](FULL_PROTOCOL.md)",
             "", "## Primary test with Gaussian noise σ = 0.30", "",
             "Lower values are better. KL measures agreement with clean decoder probabilities. Pixel MSE uses "
             "the original clean images. Times are the means of the three per-seed median synchronized reads "
             "for a batch of 128 pre-encoded GPU queries. The JSON also contains single-query and p95 timings.",
             "", "| Reader | KL | Pixel MSE | Digit 2 MSE | Digit 4 MSE | Read time |",
             "|---|---:|---:|---:|---:|---:|"]
    for n, title in METHODS.items():
        latency = "—" if n == "direct" else f"{mean(r['latency'][n]['128']['p50_ms'] for r in runs):.2f} ms"
        mse2, mse4 = [mean(x[n]["by_digit"][d]["pixel_mse"] for x in primary) for d in ("2", "4")]
        lines.append(f"| {title} | {mean(x[n]['kl'] for x in primary):.5f} | "
                     f"{mean(x[n]['pixel_mse'] for x in primary):.5f} | {mse2:.5f} | {mse4:.5f} | {latency} |")
    oracle = mean(r["oracle"]["kl"] for r in runs)
    error = mean(r["oracle_gap"]["mean"] for r in runs)
    lines += ["", f"The target-aware oracle places the attainable mean KL for convex blends of the frozen values "
              f"at approximately **{oracle - error:.5f}–{oracle:.5f}**. Its achieved pixel MSE was "
              f"{mean(r['oracle']['pixel_mse'] for r in runs):.5f}. The oracle sees clean test targets. "
              "The interval uses the numerical Frank–Wolfe gap and applies only to convex reads of these values.",
              "", "## Paired comparisons", "",
              "Each difference is candidate minus baseline on the same seed, images and corruption draws. "
              "Negative favors the candidate. Intervals are descriptive two-sided 95% Student intervals over "
              "three model seeds on this fixed benchmark, with two degrees of freedom and no multiplicity adjustment.",
              "", "| Reader | Δ KL vs Dice β = 80 [95% interval] | Δ MSE vs Dice β = 80 [95% interval] | Wins on KL |",
              "|---|---:|---:|---:|"]
    for n, title in METHODS.items():
        if n == "dice80":
            continue
        differences = deltas(n, "dice80")
        lines.append(f"| {title} | {interval_text(differences)} | {interval_text(deltas(n, 'dice80', 'pixel_mse'))} | "
                     f"{sum(d < 0 for d in differences)}/3 |")
    picked = [x[r["selected_memory"]]["kl"] - x["dice80"]["kl"] for r, x in zip(runs, primary)]
    lines += ["", "The validation-selected memory-only policy had a paired Δ KL against Dice β = 80 of "
              f"{interval_text(picked)}. The GASS-landmark residual head had Δ KL "
              f"{interval_text(deltas('residual_gass', 'direct'))} against the direct decoder and "
              f"{interval_text(deltas('residual_gass', 'residual_random'))} against the matched random-landmark head. "
              "Learning keys through the matrix solve gave a paired Δ KL of "
              f"{interval_text(deltas('matrix_keys_learned', 'matrix_keys_initial'))} against its identical "
              "frozen-key control. Both residual heads have access to the direct prediction and fit noisy/clean training pairs. "
              "The learned routing matrix uses the same pairs but can only change the weights on frozen values.",
              "", "## Transfer to other corruptions", "",
              "Mean retrieval KL across seeds. Each reader uses the settings selected on validation Gaussian σ = 0.30 for every column.",
              "", "| Reader | Clean | Gaussian .15 | Gaussian .30 | Gaussian .50 | Salt/pepper .15 | 9×9 occlusion |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for n, title in METHODS.items():
        columns = [mean(r["conditions"][condition][n]["kl"] for r in runs) for condition in
                   ("clean", "gaussian15", "gaussian30", "gaussian50", "salt_pepper15", "occlusion9")]
        lines.append(f"| {title} | " + " | ".join(f"{value:.5f}" for value in columns) + " |")
    occluded = [r["conditions"]["occlusion9"] for r in runs]
    lines += ["", f"The residual correction fitted to Gaussian noise reached KL "
              f"{average('residual_gass', 'kl'):.5f} at its training noise level. With 9×9 occlusion it reached "
              f"{mean(x['residual_gass']['kl'] for x in occluded):.5f}, while the direct decoder reached "
              f"{mean(x['direct']['kl'] for x in occluded):.5f}. The learned-key memory reader reached "
              f"{mean(x['matrix_keys_learned']['kl'] for x in occluded):.5f} on occlusion."]
    lines += ["", "## Numerical audit", "",
              "The same selected penalties were used for both solves on the first 1,024 primary test queries per seed. "
              "The simplex objective gap measures the remaining query-fit error in each objective's own units. "
              "Retrieval KL measures the readout against the clean targets on those same queries.",
              "", "| Matrix family | Deployed mean gap | 512-step mean gap | Deployed KL | 512-step KL |",
              "|---|---:|---:|---:|---:|"]
    for n in runs[0]["matrix_audit"]:
        audits = [r["matrix_audit"][n] for r in runs]
        lines.append(f"| {METHODS[n]} | {mean(a['gap']['mean'] for a in audits):.3g} | "
                     f"{mean(a['reference_gap']['mean'] for a in audits):.3g} | "
                     f"{mean(a['deployed_kl'] for a in audits):.5f} | {mean(a['reference_kl'] for a in audits):.5f} |")
    lines += ["", "## Per-seed audit", "",
              "| Seed | Final slots | Accepted edits | Learned-key RMS change | Validation-selected memory reader | Its test KL | Dice β = 80 KL |",
              "|---:|---:|---:|---:|---|---:|---:|"]
    for r, x in zip(runs, primary):
        n = r["selected_memory"]
        key_rms = r["validation"]["matrix_keys_learned"]["selected"]["settings"]["key_rms"]
        lines.append(f"| {r['seed']} | {r['slots']} | {sum(h['edits'] for h in r['history'])} | {key_rms:.4f} | {METHODS[n]} | "
                     f"{x[n]['kl']:.5f} | {x['dice80']['kl']:.5f} |")
    lines += ["", "The result files record all validation candidates, class-wise test metrics, per-example paired "
              "standard errors, warm-up and write counts, and synchronized read latencies. " +
              " ".join(f"[Seed {r['seed']}](results/full_warmup20/seed_{r['seed']}.json)" for r in runs),
              "", "## Reproduction", "",
              f"Hardware was {runs[0]['gpu']} with PyTorch {runs[0]['torch']}. Run from the repository root.",
              "", "```powershell", '.\\.venv\\Scripts\\python.exe "experiment-id 7/train_warmup.py"',
              '.\\.venv\\Scripts\\python.exe "experiment-id 7/evaluate_warmup.py"',
              '.\\.venv\\Scripts\\python.exe "experiment-id 7/report_warmup.py"', "```", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    runs = [json.loads((RESULTS / f"seed_{seed}.json").read_text(encoding="utf-8")) for seed in (0, 1, 2)]
    (HERE / "FULL_WARMUP_RESULTS.md").write_text(make_report(runs), encoding="utf-8")
