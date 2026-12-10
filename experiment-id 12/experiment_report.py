"""Tables and the two learning-curve figures for the Experiment 12 notebooks."""
from pathlib import Path
from statistics import mean, stdev

from conditional_training import ALL_METHODS, BASELINE, CORRUPTIONS, JKU_METHODS, comparison_table, load_saved_results
from memory_rules import PrototypeUsage


def scores(row, split, view="clean"):
    """Read detailed scores or recover the recorded metric from earlier JSON files."""
    if split == "test":
        detailed = row.get("test_metrics", {}).get(view)
        previous = row["test"].get(view, {})
    else:
        detailed = row["history"][-1].get(split)
        previous = row.get("validation", {}) if split == "validation" else {}
    if detailed is not None:
        return detailed
    key = "accuracy" if row["task"] == "classification" else "loss"
    return {path: {key: value} for path, value in previous.items()}


def summary(values, *, scale=1, digits=2):
    data = [v * scale for v in values if v is not None]
    if not data:
        return "—"
    text = f"{mean(data):.{digits}f}"
    if len(data) > 1:
        text += f" ± {stdev(data):.{digits}f}"
    if len(data) < len(values):
        text += f" ({len(data)}/{len(values)})"
    return text


def markdown_table(headers, rows):
    return "\n".join("| " + " | ".join(map(str, row)) + " |" for row in [headers, ["---"] * len(headers), *rows])


def epoch_end_prototype_usage(row, embed_dim):
    """Recover sampled counts. Older files need the original architecture to estimate vector bytes."""
    if row["method"] == BASELINE:
        return PrototypeUsage().stats
    history = row["history"]
    sizes = [epoch["slots"] for epoch in history if "slots" in epoch]
    if not sizes:
        return {}
    method = row["method"]
    centers = method in ("Adaptive GASS", "Recall Adaptive GASS")
    # The notebooks used float32 values, separate float32 keys for GASS,
    # and float64 centers for the two adaptive writers.
    slot_bytes = (embed_dim or 0) * (8 if centers or method == "GASS" else 4)
    capacity = row.get("settings", {}).get("capacity")
    reserved = capacity * slot_bytes if capacity is not None and not centers else None
    usage = PrototypeUsage(sizes[:1], slot_bytes, reserved)
    for size in sizes[1:]:
        usage.resize(0, size)
    has_reader = "calibrated_recall" in row.get("test", {}).get("clean", {})
    if method == "Recall Adaptive GASS" and has_reader and "slots" in history[-1]:
        usage.set_reader_bytes(sizes[-1] * slot_bytes)
    stats = usage.stats
    if embed_dim is None:
        stats = {"count": stats["count"]}
    elif capacity is None and not centers:
        del stats["allocated_mb"]
    if "slots" not in history[-1]:
        for bounds in stats.values():
            bounds.pop("final")
    return stats


def prototype_cells(seeds, key):
    bounds = [seed.get(key, {}) for seed in seeds]
    cells = []
    for field, extreme in (("min", min), ("max", max)):
        values = [entry[field] for entry in bounds if field in entry]
        if not values:
            cells.append("—")
            continue
        value = extreme(values)
        label = str(value) if key == "count" else f"{value:.6f}"
        cells.append(label if len(values) == len(seeds) else f"{label} ({len(values)}/{len(seeds)})")
    cells.append(summary([entry.get("final") for entry in bounds], digits=2 if key == "count" else 6))
    return cells


def prototype_report(groups, legacy_embed_dim):
    count_rows, storage_rows = [], []
    has_legacy = False
    for method, rows in groups.items():
        by_source = {}
        for row in rows:
            usage = row.get("prototype_usage")
            source = "Training" if usage is not None or method == BASELINE else "Saved epoch ends"
            if usage is None:
                usage = epoch_end_prototype_usage(row, legacy_embed_dim)
            has_legacy |= source == "Saved epoch ends"
            by_source.setdefault(source, []).append(usage)
        for source, seeds in by_source.items():
            prefix = [method, source, len(seeds)]
            count_rows.append([*prefix, *prototype_cells(seeds, "count")])
            storage_rows.append([*prefix, *prototype_cells(seeds, "active_mb"), *prototype_cells(seeds, "allocated_mb")])
    columns = ["Method", "Observations", "Seeds"]
    lines = ["### Prototype counts and storage",
             "Training extrema cover all class partitions together from the completed warm-up bank onward. "
             "Min and max span the saved seeds. Final is the mean of the per-seed final values with sample SD.",
             markdown_table([*columns, "Min count", "Max count", "Final count"], count_rows),
             "Active MB counts occupied prototype vectors. Allocated MB includes unused vector slots and any "
             "retained calibrated copy. Both use decimal MB (1,000,000 bytes) and exclude model parameters, "
             "writer statistics and temporary tensors.",
             markdown_table([*columns, "Active min MB", "Active max MB", "Active final MB",
                             "Allocated min MB", "Allocated max MB", "Allocated final MB"], storage_rows)]
    if has_legacy:
        lines.append("Saved epoch ends can miss changes between observations. Their MB figures are estimates "
                     "from the notebook embedding width and historical writer dtypes. A dash marks unavailable data.")
    return lines


def report_tables(records, *, legacy_embed_dim=None):
    task = records[0]["task"]
    acc = "Top-1 accuracy" if task == "classification" else "Pixel accuracy"
    loss = "cross-entropy" if task == "classification" else "pixel MSE"
    groups = {m: [r for r in records if r["method"] == m] for m in ALL_METHODS}
    clean_rows, time_rows = [], []
    noisy_rows = {kind: [] for kind in CORRUPTIONS}
    for method, rows in groups.items():
        if not rows:
            continue
        seconds = [r.get("training_seconds") for r in rows]
        measured = [v for v in seconds if v is not None]
        time_rows.append([method, f"{len(measured)}/{len(rows)}", summary(seconds, digits=1),
                          f"{sum(measured):.1f}" if measured else "—"])
        for path in scores(rows[0], "test"):
            label = {"direct": "Direct", "memory": "Retrieval", "calibrated_recall": "Calibrated recall"}[path]
            clean = [method, label, len(rows)]
            for metric in ("accuracy", "loss"):
                for split in ("train", "validation", "test"):
                    values = [scores(r, split).get(path, {}).get(metric) for r in rows]
                    clean.append(summary(values, scale=100 if metric == "accuracy" else 1,
                                         digits=2 if metric == "accuracy" else 5))
            clean_rows.append(clean)
            for kind, levels in CORRUPTIONS.items():
                cells = [method, label]
                for view in ["clean", *(f"{kind}_{level}" for level in levels)]:
                    values = [scores(r, "test", view).get(path, {}).get("accuracy") for r in rows]
                    cells.append(summary(values, scale=100))
                noisy_rows[kind].append(cells)

    lines = ["### Clean train, validation and test",
             f"{acc} is in percent. Loss is {loss}. Each entry is the mean across seeds, with sample SD when available.",
             *(["For both JKU variants, Retrieval uses the jointly trained Hopfield layer. Direct bypasses that layer "
                "using the same encoder and head. Prototype MB counts its tied slot table."]
               if any(groups[m] for m in JKU_METHODS) else []),
             markdown_table(["Method", "Readout", "Seeds", "Train acc", "Val acc", "Test acc", "Train loss",
                             "Val loss", "Test loss"], clean_rows),
             "### Training time",
             markdown_table(["Method", "Timed seeds / saved", "Seconds per seed", "Total measured seconds"], time_rows),
             *prototype_report(groups, legacy_embed_dim),
             "### Clean test differences from the no-memory baseline", comparison_table(records)]
    titles = {"gaussian": "Gaussian noise · standard deviation", "salt_pepper": "Salt-and-pepper · replacement probability",
              "occlusion": "Square occlusion · side length in pixels"}
    for kind, levels in CORRUPTIONS.items():
        lines.extend([f"### {titles[kind]}", f"{acc} (%) on the test set.",
                      markdown_table(["Method", "Readout", "Clean", *levels], noisy_rows[kind])])
    paired = []
    for view in ("gaussian_0.3", "salt_pepper_0.2", "occlusion_10"):
        available = [r for r in records if view in r["test"]]
        if available:
            paired.extend([f"**{view.replace('_', ' ')}**", comparison_table(available, view)])
    if paired:
        lines.extend(["<details><summary>Paired baseline differences at the original corruption levels</summary>",
                      *paired, "</details>"])
    if any("test_metrics" not in r for r in records):
        lines.append("Earlier runs contribute the metrics they recorded. A dash marks unavailable measurements. "
                     "A fraction gives the number of contributing seeds when coverage is partial. "
                     "Rerun an earlier method cell to collect its missing measurements.")
        legacy = [r for r in groups[BASELINE] if "test_metrics" not in r and "direct_train_metric" in r["history"][-1]]
        if legacy:
            accuracy = task == "classification"
            metric = "top-1 accuracy (%)" if accuracy else "pixel MSE"
            values = [r["history"][-1]["direct_train_metric"] for r in legacy]
            lines.append(f"The earlier no-memory baseline averaged **{summary(values, scale=100 if accuracy else 1, digits=2 if accuracy else 5)}** "
                         f"in final-epoch {metric} ({len(legacy)} seeds). The dashed training curve uses these online minibatch measurements.")
    return "\n\n".join(lines)


def plot_metrics(records, directory):
    """Save one accuracy figure and one loss figure; return them for inline display."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    task = records[0]["task"]
    groups = {m: [r for r in records if r["method"] == m] for m in ALL_METHODS}
    colors = (*plt.get_cmap("tab10").colors, "#8a3b12", "#202020")
    markers = ("o", "s", "^", "D", "v", "P", "X", "<", ">", "h", "p", "*")
    figures = {}
    for metric in ("accuracy", "loss"):
        if not any(metric in pair for r in records for pair in scores(r, "test").values()):
            continue
        scale = 100 if metric == "accuracy" else 1
        if metric == "accuracy":
            label = "Top-1 accuracy (%)" if task == "classification" else "Pixel accuracy (%)"
        else:
            label = "Cross-entropy" if task == "classification" else "Pixel MSE"
        fig = plt.figure(figsize=(14, 5.5), layout="constrained")
        grid = fig.add_gridspec(2, 3, height_ratios=(1, .17))
        train_ax = fig.add_subplot(grid[0, 0])
        val_ax = fig.add_subplot(grid[0, 1], sharex=train_ax, sharey=train_ax)
        test_ax = fig.add_subplot(grid[0, 2])
        legend_ax = fig.add_subplot(grid[1, :])
        legend_ax.set_axis_off()
        handles, test_names = [], []
        for i, (method, group) in enumerate(groups.items()):
            if not group:
                continue
            color, marker = colors[i], markers[i]
            path = "direct" if method == BASELINE else "memory"
            handles.append(Line2D([], [], color=color, marker=marker, label=method))
            for split, ax in (("train", train_ax), ("validation", val_ax)):
                by_epoch, online = {}, {}
                for row in group:
                    for epoch in row["history"]:
                        value = epoch.get(split, {}).get(path, {}).get(metric)
                        if value is not None:
                            by_epoch.setdefault(epoch["epoch"], []).append(value * scale)
                        elif "test_metrics" not in row:
                            legacy_metric = "accuracy" if task == "classification" else "loss"
                            if split == "train" and method == BASELINE and metric == legacy_metric and "direct_train_metric" in epoch:
                                online.setdefault(epoch["epoch"], []).append(epoch["direct_train_metric"] * scale)
                            elif split == "validation" and epoch["epoch"] == row["history"][-1]["epoch"]:
                                last = scores(row, split).get(path, {}).get(metric)
                                if last is not None:
                                    by_epoch.setdefault(epoch["epoch"], []).append(last * scale)
                if by_epoch:
                    epochs = sorted(by_epoch)
                    ax.plot(epochs, [mean(by_epoch[e]) for e in epochs], marker=marker, color=color,
                            linewidth=1.5, markersize=4)
                if online:
                    epochs = sorted(online)
                    ax.plot(epochs, [mean(online[e]) for e in epochs], marker=marker, color=color, linestyle="--")
                    handles.append(Line2D([], [], color=color, marker=marker, linestyle="--", label="Baseline (online train)"))
            final = [scores(r, "test").get(path, {}).get(metric) for r in group]
            points = [v * scale for v in final if v is not None]
            if points:
                test_ax.errorbar(mean(points), len(test_names), xerr=stdev(points) if len(points) > 1 else None,
                                 marker=marker, color=color, capsize=3)
                test_names.append(method)
        for name, ax in (("Training", train_ax), ("Validation", val_ax)):
            ax.set(title=name, xlabel="Epoch")
            ax.grid(axis="y", alpha=.25)
            if not ax.lines:
                ax.text(.5, .5, "No epoch measurements saved", transform=ax.transAxes, ha="center")
        train_ax.set_ylabel(label)
        epochs = sorted({e["epoch"] for r in records for e in r["history"]})
        train_ax.set_xlim(epochs[0] - .2, epochs[-1] + .2)
        if len(epochs) <= 12:
            train_ax.set_xticks(epochs)
        else:
            train_ax.xaxis.set_major_locator(MaxNLocator(nbins=10, integer=True))
        test_ax.set(title="Final clean test (mean ± SD)", xlabel=label, yticks=range(len(test_names)), yticklabels=test_names)
        test_ax.invert_yaxis()
        test_ax.grid(axis="x", alpha=.25)
        if not test_names:
            test_ax.text(.5, .5, "No test measurements saved", transform=test_ax.transAxes, ha="center")
        legend_ax.legend(handles=handles, loc="center", ncol=min(5, len(handles)), frameon=False)
        fig.suptitle(f"{records[0]['dataset']} {task} · {label}")
        fig.savefig(Path(directory) / f"{metric}.png", dpi=160)
        figures[metric] = fig
    return figures


def show_results(directory, dataset, task, cfg, *, legacy_embed_dim=None):
    from IPython.display import Image, Markdown, display
    import matplotlib.pyplot as plt

    records, missing = load_saved_results(directory, dataset, task, cfg)
    if not records:
        display(Markdown(f"No completed runs in `{directory}`."))
        return
    if missing:
        display(Markdown("**Pending seeds**  " + " · ".join(missing)))
    display(Markdown(report_tables(records, legacy_embed_dim=legacy_embed_dim)))
    for name, fig in plot_metrics(records, directory).items():
        plt.close(fig)
        display(Image(filename=str(Path(directory) / f"{name}.png")))
