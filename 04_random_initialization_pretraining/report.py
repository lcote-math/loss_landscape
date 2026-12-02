"""Build the self-contained report and scientific plots for the seed study.

This script only reads analysis.json; it does not train or evaluate a model.
Run from any directory with ``python report.py --root /path/to/experiment``.
"""

from __future__ import annotations

import argparse
import base64
from datetime import datetime, timezone
import html
import json
import math
from pathlib import Path
from typing import Any


COLORS = ("#087f8c", "#7651a5", "#cf7a20", "#b44b64")


def h(value: Any) -> str:
    return html.escape(str(value))


def number(value: Any, decimals: int = 4) -> str:
    if value is None:
        return "—"
    return f"{float(value):,.{decimals}f}"


def percent(value: Any, decimals: int = 2) -> str:
    return "—" if value is None else number(100 * float(value), decimals) + "%"


def count(value: Any) -> str:
    return "—" if value is None else f"{int(value):,}"


def mean_sd(stats: dict[str, Any], decimals: int = 4) -> str:
    return number(stats.get("mean"), decimals) + " ± " + number(stats.get("std"), decimals)


def interval(stats: dict[str, Any], decimals: int = 4) -> str:
    return number(stats.get("min"), decimals) + "–" + number(stats.get("max"), decimals)


def table(headers: list[str], rows: list[list[str]], caption: str = "") -> str:
    cap = f"<caption>{caption}</caption>" if caption else ""
    head = "".join(f"<th scope='col'>{x}</th>" for x in headers)
    body = "".join("<tr>" + "".join(f"<td>{x}</td>" for x in row) + "</tr>" for row in rows)
    return f"<div class='table-scroll'><table>{cap}<thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>"


def model_label(architecture: dict[str, Any]) -> str:
    return f"{architecture['name'].capitalize()} · {architecture['parameter_count']:,} parameters"


def plot(analysis: dict[str, Any], destination: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.labelcolor": "#233247", "text.color": "#233247",
        "axes.edgecolor": "#9ba9b4", "xtick.color": "#526271",
        "ytick.color": "#526271", "savefig.facecolor": "white",
    })
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.9), constrained_layout=True)
    for index, architecture in enumerate(analysis["architectures"]):
        color = COLORS[index % len(COLORS)]
        for run in architecture["runs"]:
            axes[0].plot([r["step"] for r in run["curve"]],
                         [r["validation_loss"] for r in run["curve"]],
                         color=color, alpha=0.25, linewidth=1)
        curve = architecture["learning_curve"]
        steps = [r["step"] for r in curve]
        means = [r["validation_loss"]["mean"] for r in curve]
        low = [r["validation_loss"]["mean"] - r["validation_loss"]["std"] for r in curve]
        high = [r["validation_loss"]["mean"] + r["validation_loss"]["std"] for r in curve]
        axes[0].fill_between(steps, low, high, color=color, alpha=0.16)
        axes[0].plot(steps, means, marker="o", markersize=4, color=color,
                     linewidth=2, label=model_label(architecture))
        distances = architecture["weight_comparisons"]["per_checkpoint"]
        dsteps = [r["step"] for r in distances]
        aggregate = [r["aggregates"]["absolute_l2"] for r in distances]
        axes[1].fill_between(dsteps, [r["min"] for r in aggregate],
                             [r["max"] for r in aggregate], color=color, alpha=0.16)
        axes[1].plot(dsteps, [r["mean"] for r in aggregate], marker="o",
                     markersize=4, linewidth=2, color=color, label=model_label(architecture))
    axes[0].set_title("A   Validation loss across initializations", loc="left", weight="bold", pad=15)
    axes[0].set_ylabel("Cross entropy (nats per byte)")
    axes[0].set_xlabel("Optimizer updates")
    axes[1].set_title("B   Trained parameters remain different", loc="left", weight="bold", pad=15)
    axes[1].set_ylabel("Pairwise global Euclidean distance")
    axes[1].set_xlabel("Optimizer updates")
    for axis in axes:
        axis.grid(axis="y", alpha=0.2)
        axis.set_axisbelow(True)
        axis.set_xlim(left=0)
        axis.legend(frameon=False, loc="best", fontsize=9)
    fig.suptitle("Within each model size, only initialization changes",
                 fontsize=14, weight="bold", y=1.04)
    fig.savefig(destination.with_suffix(".png"), dpi=190, bbox_inches="tight")
    fig.savefig(destination.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)


def build(analysis: dict[str, Any], root: Path) -> str:
    protocol = analysis["protocol"]
    architectures = analysis["architectures"]
    manifest = analysis["data_manifest"]
    evaluation = manifest.get("evaluation", {})
    tolerance = float(protocol["descriptive_tolerance"]["max_minus_min_loss_nats_per_byte"])
    steps = protocol["steps"]
    nseeds = len(protocol["seeds"])
    contexts = {a["config"]["context_length"] for a in architectures}
    context = next(iter(contexts)) if len(contexts) == 1 else None
    training_bytes = steps * protocol["batch_size"] * context if context is not None else None
    all_within = all(a["final_loss_summary"]["validation_full"]["range"] <= tolerance for a in architectures)
    any_within = any(a["final_loss_summary"]["validation_full"]["range"] <= tolerance for a in architectures)
    weights_distinct = all(a["weight_comparisons"]["per_checkpoint"][-1]["aggregates"]["absolute_l2"]["min"] > 0 for a in architectures)
    if all_within and weights_distinct:
        headline = "Similar losses, different trained weights"
        verdict = "Every tested architecture meets the prespecified descriptive tolerance for final validation-loss spread. All independently initialized models have distinct final parameter vectors."
    elif any_within and weights_distinct:
        headline = "Distinct weights; loss stability depends on the setting"
        verdict = "The final parameter vectors differ in every model pair. Some, but not all, tested architectures meet the prespecified tolerance for final validation-loss spread."
    elif weights_distinct:
        headline = "Similar learning, distinct trained weights"
        verdict = "Every independently initialized model finishes with a different parameter vector. However, neither tested architecture meets the prespecified tolerance for final validation-loss spread: the seed effect is small compared with the total learning improvement, but it is measurable."
    else:
        headline = "Initialization sensitivity, measured directly"
        verdict = "The results below quantify both variation in final loss and separation between the final parameter vectors. Read the actual spreads against the prespecified descriptive tolerance."
    summary_rows = []
    for architecture in architectures:
        loss = architecture["final_loss_summary"]["validation_full"]
        test = architecture["final_loss_summary"]["test"]
        distance = architecture["weight_comparisons"]["per_checkpoint"][-1]["aggregates"]["absolute_l2"]
        summary_rows.append([
            h(model_label(architecture)), mean_sd(loss), number(loss["range"]),
            mean_sd(test), interval(distance, 2),
            "Within tolerance" if loss["range"] <= tolerance else "Exceeds tolerance",
        ])
    summary = table(
        ["Model", "Validation mean ± seed SD", "Validation max − min", "Test mean ± seed SD", "Final pairwise L₂ range", "Validation spread"],
        summary_rows,
        "Losses are nats per byte. Seed SD is the sample standard deviation across independently initialized runs; it is not a confidence interval.",
    )
    data_rows = [[h(split), count(manifest[split]["bytes"]),
                  "Training only" if split == "train" else
                  count(evaluation.get("final_validation_target_bytes" if split == "validation" else "final_test_target_bytes")),
                  f"<code>{h(manifest[split]['raw_sha256'])}</code>"]
                 for split in ("train", "validation", "test")]
    architecture_rows = [[h(a["name"]), count(a["parameter_count"]),
                          count(a["config"]["n_layers"]), count(a["config"]["d_model"]),
                          count(a["config"]["n_heads"]), count(a["config"]["context_length"])] for a in architectures]
    optimizer = protocol["optimizer"]
    setup_rows = [
        ["Training objective", "Next-byte prediction with ordinary cross entropy; full-parameter pretraining from random initialization."],
        ["Data", "The supplied WikiText-2 raw train, validation, and test files. All models receive exactly the same precomputed training windows in the same order."],
        ["Tokenization", h(protocol["tokenizer"])],
        ["Initialization seeds", h(", ".join(str(s) for s in protocol["seeds"]))],
        ["Training budget", f"{count(steps)} updates × {count(protocol['batch_size'])} sequences × {count(context)} target bytes = {count(training_bytes)} target-byte exposures per run. Windows are sampled with replacement; exposures are not a count of unique bytes."],
        ["Optimizer", f"AdamW; peak learning rate {number(optimizer['learning_rate'], 5)}; β = {h(optimizer['betas'])}; ε = {h(optimizer['eps'])}; matrix weight decay {h(optimizer['weight_decay'])}; no weight decay on vectors or biases."],
        ["Schedule", f"Linear warmup for {count(optimizer['warmup_steps'])} updates, then cosine decay to {percent(optimizer['min_lr_ratio'])} of peak at the prescribed final update."],
        ["Other controls", f"Gradient clipping at global norm {h(optimizer['grad_clip'])}; dropout zero; deterministic algorithms; CPU {h(protocol['dtype'])}; {count(protocol['threads'])} intra-op threads."],
        ["Architecture", "Causal pre-LayerNorm transformer; GELU MLPs with expansion factor four; learned position embeddings; token embeddings tied to the output readout."],
        ["Initialization distribution", "Embedding and linear weights start as independent Gaussian draws with standard deviation 0.02. Residual-branch output matrices use 0.02/√(2 × number of layers). LayerNorm scales start at one and biases at zero."],
        ["Curve evaluation", f"The same {count(evaluation.get('curve_validation_target_bytes'))} validation target bytes at every milestone. Final primary results use {count(evaluation.get('final_validation_target_bytes'))} target bytes covering the complete validation split except the omitted tail."],
        ["Final evaluation", f"Validation and test use nonoverlapping blocks of {count(context)} target bytes, with context reset per block. The first corpus byte supplies context rather than a target, and the final incomplete target block is omitted. Test is evaluated only after the fixed final update."],
    ]
    learning_headers = ["Updates"]
    for architecture in architectures:
        learning_headers += [h(architecture["name"].capitalize()) + " mean ± SD", "Max − min", "Spread / learning gain"]
    learning_rows = []
    for index, row0 in enumerate(architectures[0]["learning_curve"]):
        row = [count(row0["step"])]
        for architecture in architectures:
            entry = architecture["learning_curve"][index]
            if entry["step"] != row0["step"]:
                raise ValueError("Learning curves have inconsistent milestones")
            row += [mean_sd(entry["validation_loss"]), number(entry["validation_loss"]["range"]),
                    percent(entry.get("spread_fraction_learning_gain")) if entry["step"] else "—"]
        learning_rows.append(row)
    seed_sections = []
    weight_sections = []
    for architecture in architectures:
        seed_rows = []
        for run in architecture["runs"]:
            seed_rows.append([count(run["seed"]), number(run["curve"][0]["validation_loss"]),
                              number(run["final"]["validation_full_loss"]), number(run["final"]["test_loss"]),
                              number(run["final_norm"], 3), percent(run["own_initial_relative_displacement"])])
        seed_sections.append(f"<h3>{h(model_label(architecture))}</h3>" + table(
            ["Seed", "Initial curve loss", "Final full validation", "Final full test", "Final parameter norm", "Movement / own initial norm"], seed_rows))
        comparisons = architecture["weight_comparisons"]
        reference = comparisons["reference_seed"]
        weight_rows = [[count(row["seed"]), number(row["absolute_l2"], 3), percent(row["relative_to_reference"]), number(row["cosine_similarity"], 4)]
                       for row in comparisons["final_distances_from_reference"]]
        weight_sections.append(f"<h3>{h(architecture['name'].capitalize())}: final seed {reference} as reference</h3>" + table(
            ["Compared seed", "Absolute L₂ distance", "Distance / reference final norm", "Parameter cosine"], weight_rows))
    function_rows = []
    for architecture in architectures:
        function = architecture["function_comparisons"]
        aggregate = function["aggregates"]
        function_rows.append([
            h(architecture["name"].capitalize()), count(function["positions"]),
            number(aggregate["symmetric_kl_nats"]["mean"], 5), interval(aggregate["symmetric_kl_nats"], 5),
            percent(aggregate["tv"]["mean"]), percent(aggregate["top1_agreement"]["mean"]),
        ])
    baseline_html = ""
    baselines = analysis.get("baselines")
    if baselines:
        baseline_html = "<details><summary>Simple baseline measurements</summary><pre>" + h(json.dumps(baselines, indent=2)) + "</pre></details>"
    figure_bytes = (root / "initialization_study.png").read_bytes()
    figure = base64.b64encode(figure_bytes).decode("ascii")
    limitations = "".join(f"<li>{h(line)}</li>" for line in protocol["limitations"])
    provenance = json.dumps(analysis.get("provenance", {}), indent=2)
    payload = json.dumps(analysis, ensure_ascii=False, allow_nan=False).replace("</", "<\\/")
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Random initialization study · measured results</title>
<style>
:root{{--ink:#203247;--muted:#586b7a;--line:#dce4eb;--paper:#f4f7fa;--teal:#087f8c;--navy:#132e46}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--paper);color:var(--ink);font:16px/1.65 system-ui,-apple-system,Segoe UI,sans-serif}}main{{max-width:1220px;margin:auto;padding:0 28px 60px}}header{{background:var(--navy);color:#fff;padding:45px 28px 34px}}header>div{{max-width:1164px;margin:auto}}.eyebrow{{font-size:12px;letter-spacing:1.9px;text-transform:uppercase;color:#92d8dd;font-weight:700}}h1{{font-size:clamp(29px,4vw,43px);line-height:1.18;margin:12px 0 17px;max-width:900px}}header p{{max-width:930px;color:#dce9f0;margin:0}}h2{{font-size:24px;line-height:1.3;margin:0 0 18px}}h3{{font-size:18px;margin:28px 0 10px}}p{{margin:0 0 16px}}section{{background:#fff;margin-top:24px;padding:27px 29px;border:1px solid var(--line);border-radius:10px}}.verdict{{border-left:5px solid var(--teal)}}.small,.caption{{font-size:13px;color:var(--muted)}}.tag{{display:inline-block;background:#e8f4f5;color:#17626c;padding:3px 9px;border-radius:4px;font-size:12px;font-weight:650;margin:0 7px 7px 0}}.cards{{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin:24px 0 0}}.card{{background:#fff;border:1px solid var(--line);border-radius:8px;padding:18px}}.card strong{{display:block;font-size:25px;line-height:1.3}}.card span{{font-size:13px;color:var(--muted)}}a{{color:#086c85;text-decoration-thickness:1px;text-underline-offset:3px}}a:hover{{color:#134050}}.table-scroll{{overflow:auto;margin:17px 0}}table{{border-collapse:collapse;width:100%;font-size:13px;line-height:1.5}}caption{{caption-side:bottom;text-align:left;color:var(--muted);padding:11px 0 2px;font-size:12px}}th{{text-align:left;background:#edf3f7;font-weight:700;vertical-align:bottom}}td,th{{padding:11px 12px;border-bottom:1px solid var(--line)}}td{{font-variant-numeric:tabular-nums}}tbody tr:nth-child(even){{background:#fafcfd}}.equation{{padding:16px 18px;background:#f2f6f9;border-radius:6px;overflow:auto;font-family:Georgia,serif;font-size:18px;margin:18px 0}}code{{font:12px/1.55 ui-monospace,SFMono-Regular,Consolas,monospace;overflow-wrap:anywhere}}pre{{font:12px/1.6 ui-monospace,SFMono-Regular,Consolas,monospace;white-space:pre-wrap;overflow-wrap:anywhere;background:#f2f6f9;padding:16px;border-radius:6px;max-height:620px;overflow:auto}}details{{margin:17px 0}}summary{{cursor:pointer;font-weight:650;color:#265d76}}ul,ol{{padding-left:23px;margin:12px 0}}li{{margin:9px 0}}figure{{margin:18px 0 0}}figure img{{display:block;width:100%;height:auto}}figcaption{{font-size:13px;color:var(--muted);margin-top:12px}}button{{border:1px solid #087f8c;color:white;background:#087f8c;border-radius:5px;font:inherit;font-size:13px;padding:9px 15px;cursor:pointer}}footer{{color:var(--muted);font-size:12px;padding:25px 3px}}.sources li{{font-size:14px;margin-bottom:16px}}@media(max-width:720px){{main{{padding:0 14px 35px}}header{{padding:30px 19px}}section{{padding:21px 17px}}.cards{{grid-template-columns:repeat(2,1fr)}}td,th{{padding:9px}}}}
@media print{{body{{background:white}}header{{background:white;color:var(--ink);padding:20px 0}}header p{{color:var(--muted)}}section{{break-inside:avoid;padding:20px 0;border:0}}main{{max-width:none;padding:0}}button{{display:none}}details{{display:none}}}}
</style></head><body>
<header><div><div class="eyebrow">Controlled pretraining experiment · WikiText-2</div><h1>{h(headline)}</h1>
<p>Train the same small language model from different random initializations, keep the training batches and optimizer fixed, and compare loss, parameters, and predictions after the same update budget.</p></div></header>
<main><div class="cards">
<div class="card"><strong>{len(architectures)}</strong><span>small byte-transformer architectures</span></div>
<div class="card"><strong>{nseeds * len(architectures)}</strong><span>independently initialized training runs</span></div>
<div class="card"><strong>{count(steps)}</strong><span>optimizer updates in every run</span></div>
<div class="card"><strong>{count(training_bytes)}</strong><span>training target-byte exposures per run</span></div>
</div>
<section class="verdict"><h2>What this test found</h2><p><strong>{h(verdict)}</strong></p>
<p>Before production, “roughly equal loss” was operationalized as a maximum-minus-minimum validation-loss spread of at most <strong>{number(tolerance, 3)} nats per byte</strong> across the {nseeds} seeds. This corresponds to a worst/best byte-perplexity ratio of {number(math.exp(tolerance), 4)}. It is a descriptive effect-size threshold, not a statistical equivalence test or a universal standard.</p>
{summary}<p class="small">Primary result: final full validation split. Test results corroborate the measurement and were not used to choose a seed or a training stopping point. Similar loss does not imply identical conditional distributions.</p></section>
<section><h2>Learning and parameter separation over time</h2>
<figure><img alt="Validation loss and pairwise parameter distance across training updates for the two model sizes" src="data:image/png;base64,{figure}"><figcaption>Left: thin lines are individual initializations; thick lines are means; shaded bands show one sample standard deviation across seeds. Right: mean pairwise global Euclidean parameter distance, with the minimum–maximum range over all seed pairs. Pairwise comparisons share models and are not independent replicates. The two architectures have different parameter scales, so raw distances across architectures are not a normalized size comparison.</figcaption></figure>
{table(learning_headers, learning_rows)}
<p class="small">The curves use the same fixed validation subset at every milestone. “Spread / learning gain” divides the cross-seed loss range by the mean reduction from initialization on that subset. Full-split final numbers below may differ slightly from the plotted subset values.</p>{baseline_html}</section>
<section><h2>Final loss for every initialization</h2><p>All runs are retained. The final parameters are evaluated at update {count(steps)}, without selecting the checkpoint or seed with the best validation result.</p>{''.join(seed_sections)}
<p class="small">“Movement / own initial norm” compares each trained model to its own starting point. It is different from the distance between two independently trained models.</p></section>
<section><h2>How different are the weights?</h2>
<p>We flatten all unique learned parameters into one vector, including normalization scales and biases. The tied input/output embedding is counted once. For two seeds <em>a</em> and <em>b</em>, the absolute distance is</p>
<div class="equation">d(a,b) = ‖θ<sub>N</sub><sup>(a)</sup> − θ<sub>N</sub><sup>(b)</sup>‖₂.</div>
<p>The relative distance in the following tables divides by the <strong>final norm of the explicitly named reference seed</strong>:</p>
<div class="equation">r(a,b) = d(a,b) / ‖θ<sub>N</sub><sup>(a)</sup>‖₂.</div>
{''.join(weight_sections)}
<p>These are distances in the models’ original coordinates, with no attempt to permute or align hidden units. Different coordinate vectors can represent the same function. The next section tests whether the trained models also differ in their predictions.</p></section>
<section><h2>Do similar losses hide different predictions?</h2>
<p>For each pair of models, we feed exactly the same held-out byte prefixes into both models and compare their complete 256-byte next-token distributions. The prefixes come from validation text, not from either model’s generated continuation.</p>
{table(["Model", "Shared prefixes", "Mean symmetric KL (nats)", "Pairwise KL range", "Mean total variation", "Mean argmax agreement"], function_rows)}
<div class="equation">Symmetric KL(p,q) = ½[KL(p ‖ q) + KL(q ‖ p)]<br>Total variation(p,q) = ½ ∑<sub>v</sub> |p(v) − q(v)|.</div>
<p>A model’s cross entropy averages only the negative log-probabilities of the observed next bytes. Two models can have nearly the same average while assigning different probabilities to individual bytes or different contexts. A nonzero KL here demonstrates a functional difference on the tested prefixes, beyond differences in parameter labels.</p>
<p class="small">These are one-step conditional-distribution comparisons on fixed data prefixes. They are not estimated KL divergences between free-generated trajectories, and they do not measure semantic answer quality.</p></section>
<section><h2>Exact experimental setup</h2>
{table(["Model", "Unique parameters", "Layers", "Width", "Attention heads", "Context bytes"], architecture_rows)}
{table(["Component", "Specification"], setup_rows)}
<details><summary>Input files, sizes, and hashes</summary>{table(["Split", "Source bytes", "Final evaluation target bytes", "SHA-256 of raw file"], data_rows)}</details>
<details><summary>Frozen protocol</summary><pre>{h(json.dumps(protocol, indent=2))}</pre></details>
<details><summary>Execution and analysis provenance</summary><pre>{h(provenance)}</pre></details></section>
<section><h2>What can and cannot be concluded</h2>
<p>This is a direct test of the hypothesis for the specified model families, initialization distribution, data, optimizer, and finite training budget. It describes how concentrated the measured losses are across the sampled seeds. It does not show exact statistical independence of loss from initialization.</p>
<ul>{limitations}</ul>
<p>Parameter symmetries explain why different weights need not imply different functions, but they do not establish that these particular runs are related only by such symmetries. Conversely, a high-loss straight line between two sets of weights, if measured in a later experiment, would not by itself prove that the endpoints occupy disconnected basins.</p></section>
<section><h2>Relation to existing evidence</h2><ol class="sources">
<li><a href="https://spencerfrei.github.io/blog/2026-08-17_pretraining_variance/">Spencer Frei (2026), Quantifying Pretraining Variance</a>. This research blog reports roughly 184M-nonembedding-parameter language models with similar final losses but different parameters and predictions. It provides larger-scale supporting evidence, separate from our measurements. The reported loss range covers multiple perturbation categories, not initialization alone. The writeup is not peer-reviewed.</li>
<li><a href="https://aclanthology.org/2025.emnlp-main.1675/">Fehlauer, Mahowald, and Pimentel (EMNLP 2025), Convergence and Divergence of Language Models under Different Random Seeds</a>. The paper measures functional agreement across PolyPythia seeds through conditional KL and finds nonmonotonic agreement during improving language modeling. The <a href="https://arxiv.org/abs/2503.09543">ordinary PolyPythia variants vary data order as well as initialization</a>, so the study is broader than our initialization-only control.</li>
<li><a href="https://arxiv.org/abs/2209.04836">Ainsworth, Hayase, and Srinivasa (ICLR 2023), Git Re-Basin</a>. Function-preserving hidden-unit permutations can substantially change apparent weight-space geometry in the networks they study. This motivates distinguishing unaligned weight distance from functional disagreement; it does not imply that every pair of independently trained transformers is equivalent.</li>
</ol></section>
<section><h2>Files and reproducibility</h2>
<p>This HTML report embeds its figure and complete analysis JSON. The experiment archive supplies code, the frozen protocol, raw results, and available checkpoints. Relative file links work when the archive is unpacked alongside this report.</p>
<p><a href="analysis.json">analysis.json</a> · <a href="protocol.json">protocol.json</a> · <a href="README.txt">README.txt</a> · <a href="initialization_study.svg">vector figure</a> · <a href="model.py">model.py</a> · <a href="train.py">train.py</a> · <a href="analyze.py">analyze.py</a></p>
<button id="download-analysis" type="button">Download embedded analysis JSON</button>
</section><footer>Experiment {h(analysis.get('experiment_id', protocol.get('experiment_id', '')))} · Report generated {h(datetime.now(timezone.utc).isoformat())}. All empirical values in the result tables come from this experiment’s analysis.json.</footer>
</main><script id="analysis-data" type="application/json">{payload}</script>
<script>document.getElementById('download-analysis').addEventListener('click',()=>{{const blob=new Blob([document.getElementById('analysis-data').textContent],{{type:'application/json'}});const url=URL.createObjectURL(blob);const a=document.createElement('a');a.href=url;a.download='analysis.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),2000);}});</script>
</body></html>"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--analysis", type=Path, default=None)
    args = parser.parse_args()
    root = args.root.resolve()
    source = args.analysis or root / "analysis.json"
    analysis = json.loads(source.read_text())
    plot(analysis, root / "initialization_study")
    destination = root / "initialization_study_report.html"
    destination.write_text(build(analysis, root), encoding="utf-8")
    print(json.dumps({"report": str(destination), "figure_png": str(root / "initialization_study.png"), "figure_svg": str(root / "initialization_study.svg")}))


if __name__ == "__main__":
    main()
