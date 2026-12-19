import ast
from collections import Counter
import json
import math
from pathlib import Path
cwd = Path(__file__).parent

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import stim
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter, MaxNLocator

from spidercat.utils import get_circuit_depth, get_num_cnots, get_project_root, get_repo_root, load_stim_circuit


def get_plots_dir() -> Path:
    plots_dir = get_repo_root() / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    return plots_dir


def _parse_error_counts(raw_val) -> dict[int, int]:
    if isinstance(raw_val, dict):
        return {int(k): int(v) for k, v in raw_val.items()}
    parsed = ast.literal_eval(str(raw_val))
    return {int(k): int(v) for k, v in parsed.items()}


def load_raw_simulation_df(
    benchmarks_dir: Path | None = None,
    method: str | None = None,
    basis: str | None = "Z",
    p: float | None = None,
) -> pd.DataFrame:
    """
    Loads raw benchmark records from key_file.csv and simulation_results/<circuit_hash>.csv,
    aggregating batch counts per circuit_hash and expanding error_counts into one row per k.
    """
    if benchmarks_dir is None:
        benchmarks_dir = get_project_root().joinpath("benchmarks")

    key_file = benchmarks_dir.joinpath("key_file.csv")
    if not key_file.exists():
        return pd.DataFrame()

    keys_df = pd.read_csv(key_file).drop_duplicates(subset=["circuit_hash"])
    if method is not None:
        keys_df = keys_df[keys_df["method"] == method]
    if basis is not None:
        keys_df = keys_df[keys_df["basis"] == basis]
    if p is not None:
        keys_df = keys_df[np.isclose(keys_df["p"], p)]

    results_dir = benchmarks_dir.joinpath("simulation_results")
    circuits_dir = benchmarks_dir.joinpath("simulated_circuits")

    rows = []
    for _, key_row in keys_df.iterrows():
        circ_hash = str(key_row["circuit_hash"])
        csv_path = results_dir.joinpath(f"{circ_hash}.csv")
        stim_path = circuits_dir.joinpath(f"{circ_hash}.stim")
        if not csv_path.exists():
            continue

        res_df = pd.read_csv(csv_path)
        if res_df.empty:
            continue

        total_samples = int(res_df["num_samples"].sum())
        num_accepted = int(res_df["num_accepted"].sum())
        if num_accepted == 0:
            continue

        agg_counts: Counter[int] = Counter()
        for raw_counts in res_df["error_counts"]:
            agg_counts.update(_parse_error_counts(raw_counts))

        circ_str = stim_path.read_text() if stim_path.exists() else ""

        for k, count in sorted(agg_counts.items()):
            rows.append({
                "method": key_row["method"],
                "n": int(key_row["n"]),
                "t": int(key_row["t"]),
                "p": float(key_row["p"]),
                "basis": key_row["basis"],
                "circuit_hash": circ_hash,
                "k": int(k),
                "count": int(count),
                "total_samples": total_samples,
                "num_accepted": num_accepted,
                "circuit": circ_str,
            })

    return pd.DataFrame(rows)


def process_simulation_df(df: pd.DataFrame) -> pd.DataFrame:
    """
    Processes a raw simulation DataFrame, adding statistical and circuit metric columns
    matching the legacy `process_samples` output schema.
    """
    from spidercat.simulate import calculate_wilson_interval

    if df.empty:
        return df.copy()

    df = df.copy()
    df["probability"] = df["count"] / df["num_accepted"]
    df["acceptance_rate"] = np.where(df["total_samples"] > 0, df["num_accepted"] / df["total_samples"], 0.0)
    df["std_error"] = np.sqrt(df["probability"] * (1.0 - df["probability"]) / df["num_accepted"])

    wilson_bounds = [
        calculate_wilson_interval(int(c), int(acc))
        for c, acc in zip(df["count"], df["num_accepted"])
    ]
    df["ci_wilson_lower"] = [b[0] for b in wilson_bounds]
    df["ci_wilson_upper"] = [b[1] for b in wilson_bounds]

    z = 1.96
    df["ci_wald_lower"] = np.maximum(0.0, df["probability"] - z * df["std_error"])
    df["ci_wald_upper"] = np.minimum(1.0, df["probability"] + z * df["std_error"])

    circuit_metrics: dict[str, tuple[int, int, int]] = {}
    for circ_hash, group in df.groupby("circuit_hash"):
        circ_str = group["circuit"].iloc[0]
        if circ_str:
            circ = stim.Circuit(circ_str)
            circuit_metrics[circ_hash] = (
                get_num_cnots(circ),
                get_circuit_depth(circ),
                circ.num_qubits,
            )
        else:
            circuit_metrics[circ_hash] = (0, 0, int(group["n"].iloc[0]))

    df["num_cx"] = df["circuit_hash"].map(lambda h: circuit_metrics[h][0])
    df["depth"] = df["circuit_hash"].map(lambda h: circuit_metrics[h][1])
    df["num_qubits"] = df["circuit_hash"].map(lambda h: circuit_metrics[h][2])
    df["num_flags"] = df["num_qubits"] - df["n"]
    df["num_paths"] = 1

    return df


def load_simulation_df(
    method: str | None = None,
    basis: str | None = "Z",
    p: float | None = None,
    benchmarks_dir: Path | None = None,
) -> pd.DataFrame:
    """Convenience function to load and process simulation results into a plot-ready DataFrame."""
    raw_df = load_raw_simulation_df(benchmarks_dir=benchmarks_dir, method=method, basis=basis, p=p)
    return process_simulation_df(raw_df)


def load_circuit_metrics(max_n: int = 100, max_t: int = 11) -> pd.DataFrame:
    """Count resources in saved single-tree preparations, retaining gaps in the grid."""
    if max_n < 3 or max_t < 1:
        raise ValueError("Expected max_n >= 3 and max_t >= 1")
    rows = []
    for t in range(1, max_t + 1):
        for n in range(3, max_n + 1):
            circuit = load_stim_circuit(n, t)
            if circuit is None:
                rows.append((n, t, np.nan, np.nan))
            else:
                rows.append((n, t, circuit.num_qubits - n, get_num_cnots(circuit)))
    return pd.DataFrame(rows, columns=["n", "t", "num_flags", "num_cx"])


def _plot_circuit_heatmap(df: pd.DataFrame, metric: str) -> Path:
    title, palette, filename = {
        "num_flags": ("Flag qubits", "crest", "flag_heatmap.pdf"),
        "num_cx": ("CNOT gates", "flare", "cnot_heatmap.pdf"),
    }[metric]
    grid = df.pivot(index="t", columns="n", values=metric).sort_index(ascending=False)
    count = df[metric].count()
    if not count:
        raise ValueError("No saved single-tree circuits in the requested range")

    # Break at multiples of 50 and use one scale for every panel.
    panels = [grid.loc[:, n:n + 49] for n in range(1, grid.columns.max() + 1, 50)]
    ticks = MaxNLocator(5, integer=True).tick_values(0, max(1, df[metric].max()))
    panel_height = max(0.9, 0.32 * len(grid))
    max_cols = max(len(panel.columns) for panel in panels)
    width = max(11, 1.1 + 0.33 * max_cols)
    height = 1.6 + len(panels) * (0.55 + panel_height)
    fig = plt.figure(figsize=(width, height))
    ink = "#192f43"
    fig.text(0.85 / width, 1 - 0.45 / height, f"SpiderCat   /   {title}",
             size=21, weight="bold", color=ink)
    fig.text(0.85 / width, 1 - 0.79 / height,
             f"{count:,} single-tree circuits  (p = 1)     ·     Data qubits n across columns",
             size=11, color=ink)
    cbar_ax = fig.add_axes([0.7, 1 - 0.57 / height, 0.27, 0.15 / height])
    for i, panel in enumerate(panels):
        bottom = 0.65 + (len(panels) - i - 1) * (panel_height + 0.55)
        panel_width = (width - 1.1) * len(panel.columns) / max_cols
        ax = fig.add_axes([0.85 / width, bottom / height, panel_width / width, panel_height / height])
        ax.set_facecolor("#e5e9ee")
        sns.heatmap(
            panel, ax=ax, cmap=palette, vmin=0, vmax=ticks[-1],
            annot=True, fmt=".0f", annot_kws={"size": 8.5}, linewidths=0.45,
            xticklabels=True, yticklabels=True, cbar=i == 0, cbar_ax=cbar_ax,
            cbar_kws={"orientation": "horizontal", "ticks": ticks},
        )
        # Pick the higher-contrast text color, including on mid-tone cells.
        mesh = ax.collections[0]
        for label in ax.texts:
            color = mesh.to_rgba(float(label.get_text()))
            label.set_color("black" if sns.utils.relative_luminance(color) > 0.179 else "white")
        ax.xaxis.tick_top()
        ax.tick_params(axis="both", labelrotation=0, length=0, labelsize=9, colors=ink)
        ax.set_xlabel("")
        ax.set_ylabel("Requested t" if len(grid) > 2 else "t", fontsize=11, color=ink, labelpad=10)
    fig.text(0.85 / width, 0.25 / height,
             "Gray cells have no saved circuit.    The generator caps t at ⌊n/2⌋ − 1 for small n.",
             size=10, color=ink)
    path = get_plots_dir() / filename
    fig.savefig(path)
    plt.close(fig)
    return path


def visualise_circuit_heatmaps(max_n: int = 100, max_t: int = 11) -> tuple[Path, Path]:
    """Write flag and CNOT heatmaps in one pass over the saved Stim files."""
    df = load_circuit_metrics(max_n, max_t)
    return _plot_circuit_heatmap(df, "num_flags"), _plot_circuit_heatmap(df, "num_cx")


def visualise_flagnum_heatmap(df=None):
    """Plot saved circuits by default, or keep the legacy PNG for benchmark data."""
    if df is None:
        return _plot_circuit_heatmap(load_circuit_metrics(), "num_flags")

    pivot_table = df.pivot_table(index='t', columns='n', values='num_flags', aggfunc='mean')

    pivot_table.sort_index(ascending=False, inplace=True)

    # --- DYNAMIC SIZING LOGIC ---
    num_rows = len(pivot_table.index)
    num_cols = len(pivot_table.columns)

    cell_size = 0.6
    fig_width = (num_cols * cell_size)
    fig_height = (num_rows * cell_size) + (3 * cell_size)

    # Create figure with calculated dimensions
    plt.figure(figsize=(fig_width, fig_height), dpi=300)

    # Plot Heatmap
    ax = sns.heatmap(
        pivot_table,
        annot=True,
        # fmt=".1%",
        cmap="RdYlBu",
        linewidths=0.5,
        linecolor='white',
        square=True,
        annot_kws={"size": 10},
        cbar_kws={'label': 'Number of flags', 'shrink': 0.7}
    )

    # Styling
    ax.set_title("Number of flags", fontsize=14)
    ax.set_xlabel("Cat State Size (n)", fontsize=12)
    ax.set_ylabel("Fault-distance (t)", fontsize=12)

    # Ensure X and Y ticks are horizontal and visible
    plt.xticks(rotation=0)
    plt.yticks(rotation=0)

    ax.tick_params(left=True, bottom=True, length=5)

    plt.tight_layout()
    plt.savefig(get_plots_dir() / "AR_heatmap.png")
    # plt.show()
    plt.close()


def visualise_clean_stacked_comparison(methods_data_dict):
    # 1. Prepare Data and find Global Limits
    pivots = {}
    all_n = set()
    all_t = set()
    v_min, v_max = float('inf'), float('-inf')

    for name, data in methods_data_dict.items():
        df = pd.DataFrame(data)
        df_filtered = df[(df['n'] <= 50) & ((df['n'] // 2) > df['t'])].copy()
        pt = df_filtered.pivot_table(index='t', columns='n', values='num_cx', aggfunc='mean')
        pt.sort_index(ascending=False, inplace=True)
        pivots[name] = pt

        # Track all possible n and t values to create a master grid
        all_n.update(pt.columns)
        all_t.update(pt.index)
        v_min = min(v_min, pt.min().min())
        v_max = max(v_max, pt.max().max())

    # Sort the master coordinates
    master_n = sorted(list(all_n))
    master_t = sorted(list(all_t), reverse=True)

    # --- DISCRETE COLORBAR LOGIC ---
    # Create discrete boundaries (integers from v_min to v_max)
    # If num_flags are floats, you can adjust the step (e.g., np.arange(v_min, v_max + 0.5, 0.5))
    boundaries = np.arange(np.floor(v_min), np.ceil(v_max) + 1, 1)
    n_colors = len(boundaries) - 1
    cmap = plt.get_cmap("cubehelix_r", n_colors)
    norm = BoundaryNorm(boundaries, n_colors)

    # 2. Setup Figure
    num_methods = len(pivots)
    # Taller figure, slightly wider to accommodate the n=100 case
    fig, axes = plt.subplots(num_methods, 1, figsize=(20, 3.3 * num_methods),
                             sharex=False, sharey=False, dpi=150)

    if num_methods == 1: axes = [axes]

    # Create trivial mask: n <= t/2
    trivial_mask = pd.DataFrame(False, index=master_t, columns=master_n)
    for t_val in master_t:
        for n_val in master_n:
            if t_val >= n_val // 2:
                trivial_mask.loc[t_val, n_val] = True

    # 3. Plot each method
    for i, (name, pt) in enumerate(pivots.items()):
        # IMPORTANT: Reindex so every plot has the same columns/rows as the largest one
        # This aligns the "Spider Cat" perfectly with the smaller methods
        aligned_pt = pt.reindex(index=master_t, columns=master_n)

        # Create a mask: True for cells with no data (NaN)
        mask = aligned_pt.isnull()

        sns.heatmap(
            aligned_pt,
            ax=axes[i],
            mask=mask,  # This hides the "empty" cells entirely
            annot=True,
            fmt=".0f",
            square=True,
            cmap=cmap,
            norm=norm,  # Apply the discrete norm here
            cbar=False,  # We will add one single colorbar at the end
            linewidths=.5,
            linecolor='#eeeeee',
            annot_kws={"size": 12}
        )

        # PASS 1: Plot the "Trivial" grey squares
        # We use a solid grey color for anything in the trivial mask
        sns.heatmap(
            trivial_mask.astype(int),
            mask=~trivial_mask,  # Hide non-trivial cells
            ax=axes[i],
            cmap=ListedColormap(['#d3d3d3']),  # Light Grey
            cbar=False,
            annot=False,
            square=True,
            linewidths=.5,
        )

        if name == "SpiderCat":
            special_mask = pd.DataFrame(0, index=master_t, columns=master_n)
            special_mask_label = pd.DataFrame("", index=master_t, columns=master_n)
            special_mask.loc[5, 12] = 1
            special_mask_label.loc[5, 12] = "*"
            special_mask.loc[7, 26] = 3
            special_mask_label.loc[7, 26] = "#"
            special_mask.loc[6, range(14, 21)] = 2
            special_mask.loc[7, range(16, 24)] = 2
            special_mask_label.loc[6, range(14, 21)] = "$\\dagger$"
            special_mask_label.loc[7, range(16, 24)] = "$\\dagger$"
            sns.heatmap(
                special_mask.astype(float),
                mask=special_mask == 0,  # Hide non-trivial cells
                ax=axes[i],
                cmap=sns.color_palette("bright"),
                cbar=False,
                annot=special_mask_label,
                fmt='',
                square=True,
                linewidths=.5,
                annot_kws={"size": 12}
            )

        axes[i].set_title(f"{name} (Number of CNOTs)", fontweight='bold', loc='left', fontsize=18, pad=10)
        axes[i].set_ylabel("Fault-distance (t)", fontsize=12)
        axes[i].set_xlabel("")
        axes[i].tick_params(labelsize=12)
        # axes[i].set_xticklabels(axes[i].get_xticks(), size=12)
        # axes[i].set_yticklabels(axes[i].get_yticks(), size=12)
        # axes[i].tick_params(axis='both', which='both', length=0)  # Clean look

    # 4. Global Styling
    axes[-1].set_xlabel("Cat State Size (n)", fontsize=15, labelpad=15)

    # 5. Manual Layout & Colorbar
    # subplots_adjust is better than tight_layout when using add_axes
    # We leave a large bottom margin (0.15) for the colorbar and X-labels
    plt.subplots_adjust(left=0.1, right=0.95, top=0.92, bottom=0.2, hspace=0.35)

    # Position the colorbar AXIS relative to the figure: [left, bottom, width, height]
    # We put it lower (0.07) so it doesn't hit the X-axis label
    cbar_ax = fig.add_axes([0.125, -0.02, 0.75, 0.02])

    # Create the discrete colorbar
    cb = fig.colorbar(
        plt.cm.ScalarMappable(norm=norm, cmap=cmap),
        cax=cbar_ax,
        orientation='horizontal',
        ticks=np.arange(np.floor(v_min), np.ceil(v_max) + 1, 4)  # Ensures ticks land on the discrete boundaries
    )
    cb.ax.tick_params(labelsize=12)
    cb.set_label('Number of CNOTs', fontsize=15, labelpad=12)

    plt.tight_layout()
    plt.savefig(get_plots_dir() / "cx_heatmap.pdf", bbox_inches='tight', dpi=1200)
    plt.close()


# Run it with your methods_data_dict


def visualise_pk_per_n(df, t):
    # Filter for only 1 <= k <= 5
    df_filtered = df[(df['n'] >= 8) & (df['t'] == t) & df['k'].between(0, t+2)].copy()

    if df_filtered.empty:
        print("No data found for 1 <= k <= 5.")
        return

    # Create the label for the legend
    # FIX: We use 'k' to generate the label "k=1", "k=2", etc.
    df_filtered['k_label'] = df_filtered['k'].apply(lambda x: f"k={int(x)}")

    # Sort to ensure legend appears in order k=1, k=2, ...
    df_filtered.sort_values(by=['k', 'n'], inplace=True)

    # ---------------------------------------------------------
    # 3. Plotting
    # ---------------------------------------------------------
    plt.figure(figsize=(10, 6), dpi=120)

    # Use the 'viridis' palette exactly as requested before
    sns.lineplot(
        data=df_filtered,
        x='n',
        y='probability',  # This matches the key in your new stats dict
        hue='k_label',
        style='k_label',
        markers=['o'] * 5,
        dashes=False,
        palette='viridis',
        markersize=8,
        linewidth=2
    )

    # Y-Axis Log Scale
    plt.yscale('log')

    # Axis Labels
    plt.xlabel("Cat State Size", fontsize=12)
    plt.ylabel("$P_k$", fontsize=12)

    # Grid Styling (Light dashed lines)
    plt.grid(True, which="both", ls="-", color='lightgrey', alpha=0.5)

    # Legend Styling (Top, Horizontal, No Box)
    # bbox_to_anchor moves it above the plot, ncol=5 makes it horizontal
    plt.legend(
        title="",
        loc='lower center',
        bbox_to_anchor=(0.5, 1.02),
        ncol=5,
        frameon=False,
        fontsize=10
    )

    plt.tight_layout()
    plt.savefig(get_plots_dir() / f"Pk_per_n_at_t{t}.png", dpi=1200)
    # plt.show()
    plt.close()


def visualise_pk_per_t_1(df, n):
    results = []

    grouped = df.groupby(['n', 't', 'p'])

    for (n, t, p), group in grouped:
        acc_rate = group['acceptance_rate'].iloc[0]

        # Calculate expected value: Sum(k * probability)
        # 'probability' here is P(k | accepted)
        mean_faults = (group['k'] * group['probability']).sum()

        results.append({
            'n': n,
            't': t,
            'p': p,
            'acceptance_rate': acc_rate,
            'mean_faults': mean_faults
        })

    df_summary = pd.DataFrame(results)
    df_summary['mean_faults'] = df_summary['mean_faults'].replace(0, np.nan)

    plt.figure(figsize=(10, 6), dpi=300)
    fig, ax = plt.subplots()
    sns.lineplot(
        data=df_summary,
        x='p',
        y='mean_faults',
        hue='t',
        palette='viridis',
        marker='s',
        linewidth=2
    )
    plt.xscale('log')
    plt.title(f"Threshold Plot: Average Faults vs Physical Error @ n={n}")
    plt.ylabel(r"Average Number of Faults ($\mathbb{E}[k]$)")
    plt.xlabel("Physical Error Rate ($p$)")
    plt.grid(True, which="both", ls="--", alpha=0.5)
    plt.legend(title="Error Probability", loc='upper left')
    ax2 = plt.twinx()

    sns.lineplot(
        data=df_summary,
        x='p',
        y='acceptance_rate',
        hue='t',
        palette='viridis',
        marker='o',
        linestyle=':',
        linewidth=1.5,
        alpha=0.5,
        ax=ax2,
    )
    plt.ylabel(r"Acceptance Rate")
    plt.legend(title="Acceptance Rate", loc='upper right')
    ax2.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))

    plt.tight_layout()
    plt.savefig(get_plots_dir() / f"EPk_per_p_at_n{n}.pdf", dpi=1200)
    # plt.show()
    plt.close()


def visualise_pk_per_t_2(df, n):
    results = []

    df_filtered = df[df['k'] <= 4]
    grouped = df_filtered.groupby(['n', 't', 'p'])

    for (n, t, p), group in grouped:
        acc_rate = group['acceptance_rate'].iloc[0]

        # Calculate expected value: Sum(k * probability)
        # 'probability' here is P(k | accepted)
        mean_faults = (group['probability']).sum()

        results.append({
            'n': n,
            't': t,
            'p': p,
            'acceptance_rate': 1 - acc_rate,
            'mean_faults': mean_faults
        })

    df_summary = pd.DataFrame(results)
    df_summary['mean_faults'] = df_summary['mean_faults'].replace(0, np.nan)

    plt.figure(figsize=(10, 6), dpi=100)
    sns.lineplot(
        data=df_summary,
        x='p',
        y='mean_faults',
        hue='t',
        palette='viridis',
        marker='s',
        linewidth=2
    )
    plt.xscale('log')
    plt.title(f"Probability of 4 or less faults vs Physical Error @ n={n}")
    plt.ylabel(r"Probability of 4 or less faults ($\mathbb{P}(k \leq 4)$)")
    plt.xlabel("Physical Error Rate ($p$)")
    plt.grid(True, which="both", ls="--", alpha=0.5)
    plt.legend(title="Error Probability", loc='upper left')
    plt.gca().yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    ax2 = plt.twinx()

    sns.lineplot(
        data=df_summary,
        x='p',
        y='acceptance_rate',
        hue='t',
        palette='viridis',
        marker='o',
        linestyle=':',
        linewidth=1.5,
        alpha=0.5,
        ax=ax2,
    )
    plt.ylabel(r"Rate of Post-Selection")
    plt.legend(title="Post-Selection", loc='upper right')
    ax2.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))

    plt.tight_layout()
    plt.savefig(get_plots_dir() / f"k_less_4_per_p_at_n{n}.png")
    # plt.show()
    plt.close()


def visualise_flag_and_ar(methods_data_dict, t, p: float | None = None):
    """
    Compares how different methods scale with n, using the metric 'Expected distance from error':
    sum all w P(fault has weight w) * max(t - w, 0)
    """
    results = []

    # 1. Data Aggregation
    for method_name, raw_data in methods_data_dict.items():

        if isinstance(raw_data, tuple):
            t_extra = raw_data[1]
            raw_data = raw_data[0]
            df = pd.DataFrame(raw_data)
            scope_df = df[df['n'].between(8, 50) & (df['t'] == (t + t_extra))]
        else:
            df = pd.DataFrame(raw_data)
            scope_df = df[df['n'].between(8, 50) & (df['t'] == t)]

        if p is not None and 'p' in scope_df.columns:
            scope_df = scope_df[np.isclose(scope_df['p'], p)]

        if scope_df.empty:
            p_msg = f" at p={p}" if p is not None else ""
            print(f"Warning: No data for method '{method_name}' at t={t}{p_msg}")
            continue

        for n, group in scope_df.groupby('n'):
            acc_rate = group['acceptance_rate'].iloc[0]
            num_flags = group['num_flags'].iloc[0]

            results.append({
                'n': n,
                'method': method_name,
                'acceptance_rate': acc_rate,
                'num_flags': num_flags,
            })

    if not results:
        print("No valid data found to plot.")
        return

    plot_df = pd.DataFrame(results)

    # 2. Setup Plot
    fig, ax1 = plt.subplots(figsize=(10, 7), dpi=120)
    ax2 = ax1.twinx()  # Create secondary Y-axis
    ax2.invert_yaxis()

    unique_methods = plot_df['method'].unique()
    palette = sns.color_palette("bright", len(unique_methods))
    method_colors = dict(zip(unique_methods, palette))

    # 3. Plotting Loop
    for method in unique_methods:
        subset = plot_df[plot_df['method'] == method].sort_values('n')
        color = method_colors[method]

        ax2.plot(
            subset['n'], subset['acceptance_rate'],
            color=color, linestyle=':', linewidth=1.5, marker='x', alpha=0.7
        )

        ax1.plot(
            subset['n'], subset['num_flags'],
            color=color, linestyle='-', linewidth=2, marker='o',
            label=method
        )

    # 4. Styling & Legends
    ax1.set_ylabel("Number of Flags", fontsize=12)
    ax1.xaxis.set_major_locator(MaxNLocator(integer=True))

    ax1.set_xlabel("Cat State Size (n)", fontsize=12)
    ax1.grid(True, which="both", ls="--", color='lightgrey', alpha=0.5)

    ax2.set_ylabel("Acceptance Rate", fontsize=12, rotation=270, labelpad=15)
    ax2.set_yscale('log')
    ax2.invert_yaxis()

    handles, labels = ax1.get_legend_handles_labels()
    legend1 = ax1.legend(handles, labels, title="Method", loc='center left')
    ax1.add_artist(legend1)

    style_lines = [
        Line2D([0], [0], color='black', lw=2, linestyle='-', marker='o'),
        Line2D([0], [0], color='black', lw=1.5, linestyle=':', marker='x')
    ]

    style_labels = ['Number of Flags', "Acceptance Rate"]
    ax1.legend(style_lines, style_labels, loc='lower center')

    plt.title(f"Method Comparison: Number of Flags & Acceptance Rate vs CAT state size (t={t})", fontsize=14)
    plots_dir = get_plots_dir()
    p_str = f"_p{p}" if p is not None else ""
    plt.tight_layout()
    plt.savefig(plots_dir / f"flags_and_AR_per_n_at_t{t}{p_str}.png", dpi=600)
    if p_str:
        plt.savefig(plots_dir / f"flags_and_AR_per_n_at_t{t}.png", dpi=600)
    plt.close()


def visualise_expected_faults(methods_data_dict, t, p: float = 0.05):
    """
    Compares how different methods scale with n, using the metric 'Expected distance from error':
    sum all w P(fault has weight w) * max(t - w, 0)
    """
    results = []

    # 1. Data Aggregation
    for method_name, raw_data in methods_data_dict.items():

        if isinstance(raw_data, tuple):
            t_extra = raw_data[1]
            raw_data = raw_data[0]
            df = pd.DataFrame(raw_data)
            scope_df = df[df['n'].between(8, 50) & (df['t'] == (t + t_extra))]
        else:
            df = pd.DataFrame(raw_data)
            scope_df = df[df['n'].between(8, 50) & (df['t'] == t)]

        if p is not None and 'p' in scope_df.columns:
            scope_df = scope_df[np.isclose(scope_df['p'], p)]

        if scope_df.empty:
            p_msg = f" at p={p}" if p is not None else ""
            print(f"Warning: No data for method '{method_name}' at t={t}{p_msg}")
            continue

        for n, group in scope_df.groupby('n'):
            cost_of_error = group['k']
            # cost_of_error = np.where(np.logical_and(0 < group['k'], group['k'] <= t), 1 / (group['p'] ** (group['k'] - 1)), 0)
            expected_distance = (group['probability'] * cost_of_error).sum()

            acc_rate = group['acceptance_rate'].iloc[0]
            num_flags = group['num_flags'].iloc[0]
            num_cx = group['num_cx'].iloc[0]
            # depth = group['depth'].iloc[0]

            results.append({
                'n': n,
                'method': method_name,
                'expected_distance': expected_distance,
                'acceptance_rate': acc_rate,
                'num_flags': num_flags,
                'num_cx': num_cx,
                # 'depth': depth,
            })

    if not results:
        print("No valid data found to plot.")
        return

    plot_df = pd.DataFrame(results)

    # 2. Setup Plot
    fig, ax1 = plt.subplots(figsize=(7, 5), dpi=120)
    ax2 = ax1.twinx()  # Create secondary Y-axis
    ax2.invert_yaxis()

    unique_methods = plot_df['method'].unique()
    palette = sns.color_palette("bright", len(unique_methods))
    method_colors = dict(zip(unique_methods, palette))

    # 3. Plotting Loop
    for method in unique_methods:
        subset = plot_df[plot_df['method'] == method].sort_values('n')
        color = method_colors[method]

        ax2.plot(
            subset['n'], subset['acceptance_rate'],
            color=color, linestyle=':', linewidth=1.5, marker='x', alpha=0.7
        )

        ax1.plot(
            subset['n'], subset['expected_distance'],
            color=color, linestyle='-', linewidth=2, marker='o',
            label=method
        )

    # 4. Styling & Legends
    ax1.set_ylabel("Expected Number of Faults", fontsize=12)
    # ax1.set_ylabel(r"Expected Number of $\frac{1}{p^{t-1}}-$weighted Faults", fontsize=12)
    ax1.xaxis.set_major_locator(MaxNLocator(integer=True))

    ax1.set_xlabel("Cat State Size (n)", fontsize=12)
    ax1.grid(True, which="both", ls="--", color='lightgrey', alpha=0.5)

    ax2.set_ylabel("Acceptance Rate", fontsize=12, rotation=270, labelpad=15)
    ax2.set_yscale('log')
    ax2.invert_yaxis()

    loc, cta = {
        3: ('center left', (0.4, 1.)),
        4: ('upper center', (0.675, 1.0)),
        5: ('center left', (0.00, 0.)),
        6: ('center left', (0.5, 1.)),
    }.get(t, ('center left', (0.00, 0.6)))

    # style_labels = ['Expected Number of Faults', f"Probability of $>{t}$ Faults"]
    # ax1.legend(style_lines, style_labels, loc=loc, bbox_to_anchor=cta)

    handles, labels = ax1.get_legend_handles_labels()
    legend1 = ax1.legend(handles, labels, title="Method", loc=loc, bbox_to_anchor=cta)
    ax1.add_artist(legend1) 

    style_lines = [
        Line2D([0], [0], color='black', lw=2, linestyle='-', marker='o'),
        Line2D([0], [0], color='black', lw=1.5, linestyle=':', marker='x')
    ]

    style_labels = ['Expected Number of Faults', "Acceptance Rate"]
    ax1.legend(style_lines, style_labels, loc='lower center')

    # plt.title(f"Expected Number of Faults & Acceptance Rate vs CAT state size (t={t})", fontsize=14)
    plots_dir = get_plots_dir()
    p_str = f"_p{p}" if p is not None else ""
    plt.tight_layout()
    plt.savefig(plots_dir / f"expected_faults_per_n_at_t{t}{p_str}.pdf")
    plt.savefig(plots_dir / f"expected_faults_per_n_at_t{t}{p_str}.png")
    if p_str:
        plt.savefig(plots_dir / f"expected_faults_per_n_at_t{t}.pdf")
        plt.savefig(plots_dir / f"expected_faults_per_n_at_t{t}.png")
    plt.close()


def visualise_method_comparison(methods_data_dict, t, second_y_axis="acceptance_rate", p: float | None = None):
    """
    Compares multiple methods for a fixed fault distance t with Dual Axis.

    Args:
        methods_data_dict (dict): Keys represent method names, Values are data lists.
        t (int): The fault distance to filter by.
        plot_as_failure_rate (bool): If True, plots failure rate (Log Scale).
        p (float, optional): Physical error rate to filter on.
    """
    results = []

    # 1. Data Aggregation
    for method_name, raw_data in methods_data_dict.items():

        # Filter for relevant scope
        # Note: We filter n >= 8 and t == t
        if isinstance(raw_data, tuple):
            t_extra = raw_data[1]
            raw_data = raw_data[0]
            df = pd.DataFrame(raw_data)
            scope_df = df[df['n'].between(8, 50) & (df['t'] == (t + t_extra))]
        else:
            df = pd.DataFrame(raw_data)
            scope_df = df[df['n'].between(8, 50) & (df['t'] == t)]

        if p is not None and 'p' in scope_df.columns:
            scope_df = scope_df[np.isclose(scope_df['p'], p)]

        if scope_df.empty:
            p_msg = f" at p={p}" if p is not None else ""
            print(f"Warning: No data for method '{method_name}' at t={t}{p_msg}")
            continue

        # Group by 'n' to calculate metrics per cat state size
        for n, group in scope_df.groupby('n'):
            # Metric 1: Probability of success (k < t)
            # Sum probability of all k where k < t
            cost_of_error = group['k']
            expected_num_faults = (group['probability'] * cost_of_error).sum()
            success_prob = group[group['k'] <= t]['probability'].sum()
            if 1.0 - success_prob < 1e-8:
                continue

            # Metric 2: Acceptance Rate (Constant for a specific simulation n,t)
            # We take the mean or just the first value
            acc_rate = group['acceptance_rate'].iloc[0]
            num_flags = group['num_flags'].iloc[0]
            num_cx = group['num_cx'].iloc[0]
            # depth = group['depth'].iloc[0]

            results.append({
                'n': n,
                'method': method_name,
                'success_prob': success_prob,
                'failure_prob': 1.0 - success_prob,
                'acceptance_rate': acc_rate,
                'expected_num_faults': expected_num_faults,
                'num_flags': num_flags,
                'num_cx': num_cx,
                # 'depth': depth,
            })

    if not results:
        print("No valid data found to plot.")
        return

    plot_df = pd.DataFrame(results)

    # 2. Setup Plot
    fig, ax1 = plt.subplots(figsize=(10, 7), dpi=120)
    ax2 = ax1.twinx()  # Create secondary Y-axis

    # Assign distinct colors to each method
    unique_methods = plot_df['method'].unique()
    palette = sns.color_palette("bright", len(unique_methods))
    method_colors = dict(zip(unique_methods, palette))

    # 3. Plotting Loop
    for method in unique_methods:
        subset = plot_df[plot_df['method'] == method].sort_values('n')
        color = method_colors[method]

        # --- Primary Axis (Left): Probability ---
        y_val = subset['failure_prob']

        ax1.plot(
            subset['n'], y_val,
            color=color, linestyle='-', linewidth=2, marker='o',
            label=method  # Label for legend
        )

        # --- Secondary Axis (Right): Acceptance Rate ---
        ax2.plot(
            subset['n'], subset[second_y_axis],
            color=color, linestyle=':', linewidth=1.5, marker='x', alpha=0.7
        )

    # 4. Styling & Legends

    # Left Axis Styling
    ax1.set_ylabel(f"Probability of $> {t}$ Faults (Failure)", fontsize=12)
    ax1.set_yscale('log')
    ax1.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax1.invert_yaxis()

    ax1.set_xlabel("Cat State Size (n)", fontsize=12)
    ax1.grid(True, which="both", ls="--", color='lightgrey', alpha=0.5)

    second_y_axis_label = {
        "acceptance_rate": "Acceptance Rate",
        "num_flags": "Number of Flags",
        "num_cx": "Number of CNOTs",
    }
    int_secondary_y_axis = ("num_flags", "num_cx")

    # Right Axis Styling
    ax2.set_ylabel(second_y_axis_label[second_y_axis], fontsize=12, rotation=270, labelpad=15)
    if second_y_axis in int_secondary_y_axis:
        ax2.yaxis.set_major_locator(MaxNLocator(integer=True))
        ax2.invert_yaxis()
    else:
        ax2.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    ax2.set_yscale('log')
    ax1.invert_yaxis()

    # Combined Legend Construction
    # Part A: Method Colors
    handles, labels = ax1.get_legend_handles_labels()
    legend1 = ax1.legend(handles, labels, title="Method", loc='upper center')
    ax1.add_artist(legend1)  # Preserve first legend

    # Part B: Line Styles (Explanation)
    style_lines = [
        Line2D([0], [0], color='black', lw=2, linestyle='-', marker='o'),
        Line2D([0], [0], color='black', lw=1.5, linestyle=':', marker='x')
    ]

    style_labels = ['Error Probability', "Expected Circuit Volume"]
    ax1.legend(style_lines, style_labels, loc='lower center')

    plt.title(f"Method Comparison: Error Probability vs CAT state size (t={t})", fontsize=14)
    plots_dir = get_plots_dir()
    p_str = f"_p{p}" if p is not None else ""
    plt.tight_layout()
    plt.savefig(plots_dir / f"k_less_t_per_n_at_t{t}{p_str}.png")
    if p_str:
        plt.savefig(plots_dir / f"k_less_t_per_n_at_t{t}.png")
    plt.close()


def visualise_two_panel_hybrid(methods_data_dict, t, p: float | None = None):
    """
    Compares multiple methods using a 2-panel plot (3:2 ratio).
    Top panel: Error Probability.
    Bottom panel: Dual Y-axis for Acceptance Rate and Number of Flags.
    """
    results = []

    # 1. Data Aggregation (Unchanged)
    for method_name, raw_data in methods_data_dict.items():
        if isinstance(raw_data, tuple):
            t_extra = raw_data[1]
            df = pd.DataFrame(raw_data[0])
            scope_df = df[df['n'].between(8, 50) & (df['t'] == (t + t_extra))]
        else:
            df = pd.DataFrame(raw_data)
            scope_df = df[df['n'].between(8, 50) & (df['t'] == t)]

        if p is not None and 'p' in scope_df.columns:
            scope_df = scope_df[np.isclose(scope_df['p'], p)]

        if scope_df.empty:
            continue

        for n, group in scope_df.groupby('n'):
            success_prob = group[group['k'] <= t]['probability'].sum()
            cost_of_error = group['k']
            expected_num_faults = (group['probability'] * cost_of_error).sum()
            if 1.0 - success_prob < 1e-8:
                continue

            results.append({
                'n': n,
                'method': method_name,
                'failure_prob': 1.0 - success_prob,
                'acceptance_rate': group['acceptance_rate'].iloc[0],
                'expected_num_faults': expected_num_faults,
                'num_flags': group['num_flags'].iloc[0],
                # 'depth': group['depth'].iloc[0],
            })

    if not results:
        print("No valid data found to plot.")
        return

    plot_df = pd.DataFrame(results)

    # 2. Setup 2-Panel Plot (3:2 Ratio)
    fig, (ax1, ax3) = plt.subplots(
        2, 1,
        figsize=(9, 12),
        dpi=600,
        sharex=True,
        gridspec_kw={'height_ratios': [1, 1]}  # Top is 3 parts, Bottom is 2 parts
    )

    # Create the dual Y-axis for the bottom panel
    ax2 = ax3.twinx()
    ax4 = ax1.twinx()

    unique_methods = plot_df['method'].unique()
    palette = sns.color_palette("colorblind", n_colors=4)
    method_colors = {
        "Flag at Origin": palette[2],
        "SpiderCat": palette[3],
        "MQT": palette[0],
    }

    # 3. Plotting Loop
    for method in unique_methods:
        subset = plot_df[plot_df['method'] == method].sort_values('n')
        color = method_colors[method]

        # Top Panel: Failure Probability
        ax1.plot(subset['n'], subset['expected_num_faults'], color=color, linestyle='-', marker='o', label=method)
        ax4.plot(subset['n'], subset['failure_prob'], color=color, linestyle=':', linewidth=1.5, marker='x', alpha=0.7)

        # Bottom Panel (Left Axis): Acceptance Rate
        ax3.plot(subset['n'], subset['num_flags'], color=color, linestyle='--', marker='s', alpha=0.8, markersize=5)
        ax2.plot(subset['n'], subset['acceptance_rate'], color=color, linestyle=':', marker='*', alpha=0.8)
        ax2.set_yscale("log")

        # Bottom Panel (Right Axis): Number of Flags

    # 4. Styling & Legends

    # --- Top Panel (Error Rate) ---
    ax1.set_ylabel(f"Expected Number of Faults", fontsize=12)
    ax4.set_ylabel(f"Probability of $> {t}$ Faults", fontsize=12)
    ax4.set_yscale('log')
    ax4.invert_yaxis()
    ax1.grid(True, which="both", ls="--", color='lightgrey', alpha=0.5)
    # ax1.set_title(f"Method Comparison vs Cat State Size (n) at t={t}", fontsize=14)

    # Legend for the methods (Top Panel)
    loc, cta = {
        3: ('upper right', (1., 1.)),
        4: ('center right', (1., 0.425)),
        5: ('center right', (1., 0.5)),
        6: ('center right', (1., 0.6)),
    }[t]

    handles, labels = ax1.get_legend_handles_labels()
    legend1 = ax1.legend(handles, labels, title="Method", loc=loc, bbox_to_anchor=cta)
    ax1.add_artist(legend1)

    style_lines = [
        Line2D([0], [0], color='black', lw=2, linestyle='-', marker='o'),
        Line2D([0], [0], color='black', lw=1.5, linestyle=':', marker='x')
    ]

    loc, cta = {
        3: ('upper center', (0.4, 1.)),
        4: ('upper right', (0.9, 1.)),
        5: ('upper right', (0.75, 1.)),
        6: ('upper center', (0.5, 1.)),
    }[t]

    style_labels = ['Expected Number of Faults', f"Probability of $>{t}$ Faults"]
    ax1.legend(style_lines, style_labels, loc=loc, bbox_to_anchor=cta)

    # Right Y-Axis (Number of Flags)
    ax3.set_ylabel("Number of Flags", fontsize=15)
    ax3.yaxis.set_major_locator(MaxNLocator(integer=True))

    # --- Bottom Panel (Acceptance Rate & Flags) ---
    ax3.set_xlabel("Cat State Size (n)", fontsize=15)
    ax3.xaxis.set_major_locator(MaxNLocator(integer=True))

    # Left Y-Axis (Acceptance Rate)
    ax2.set_ylabel("Acceptance Rate", fontsize=15, rotation=270, labelpad=15)
    ax3.grid(True, ls="--", color='lightgrey', alpha=0.5)

    ax2.tick_params(labelsize=12)
    ax3.tick_params(labelsize=12)

    # Custom legend for the bottom panel to explain line styles
    style_lines = {
        'Acceptance Rate': Line2D([0], [0], color='gray', linestyle=':', marker='*'),
        'Number of Flags': Line2D([0], [0], color='gray', linestyle='--', marker='s', markersize=5),
    }
    # stile_lines2 = {
    #     m: Line2D([0], [0], color=color, linestyle='--', marker='s', markersize=5) for m, color in method_colors.items()
    #     if m in unique_methods
    # }
    # ax3.legend(stile_lines2.values(), stile_lines2.keys(), loc='center left', title="Method")
    ax2.legend(style_lines.values(), style_lines.keys(), loc='center left')

    # Bring panels closer together
    plt.subplots_adjust(hspace=0.08)

    plots_dir = get_plots_dir()
    p_str = f"_p{p}" if p is not None else ""
    plt.savefig(plots_dir / f"two_panel_hybrid_t{t}{p_str}.pdf", dpi=1200, bbox_inches='tight')
    plt.savefig(plots_dir / f"two_panel_hybrid_t{t}{p_str}.png", bbox_inches='tight')
    if p_str:
        plt.savefig(plots_dir / f"two_panel_hybrid_t{t}.pdf", dpi=1200, bbox_inches='tight')
        plt.savefig(plots_dir / f"two_panel_hybrid_t{t}.png", bbox_inches='tight')
    plt.close()


def _visualise_benchmarks():
    df_all = process_simulation_df(load_raw_simulation_df(basis="Z"))
    df_sc_tree_old = df_all[df_all["method"] == "spider-cat-old"].copy() if not df_all.empty else pd.DataFrame()
    df_sc_tree_opt = df_all[df_all["method"] == "spider-cat-optimized"].copy() if not df_all.empty else pd.DataFrame()
    df_FAO = df_all[df_all["method"] == "flag-at-origin"].copy() if not df_all.empty else pd.DataFrame()
    df_MQT = df_all[df_all["method"] == "MQT"].copy() if not df_all.empty else pd.DataFrame()
    z_errors = load_simulation_df(method="spider-cat", basis="X")

    methods = {
        "SpiderCat (Old)": df_sc_tree_old,
        "SpiderCat+": df_sc_tree_opt,
        "MQT": df_MQT,
        "Flag at Origin": df_FAO
    }
    visualise_expected_faults(methods, t=2, p=0.0001)
    visualise_expected_faults(methods, t=3, p=0.0001)
    visualise_expected_faults(methods, t=4, p=0.0001)
    visualise_expected_faults(methods, t=5, p=0.0001)
    visualise_expected_faults(methods, t=6, p=0.0001)
    visualise_expected_faults(methods, t=7, p=0.0001)

    # visualise_acceptance_heatmap(df_sc_tree)
    # for t in [3, 4, 5, 6, 7]:
    #     visualise_pk_per_n(df_sc_tree, t)
    #
    # for n in [24, 50, 80]:
    #     with open(f"simulation_data/simulation_results_t_p_n{n}.json", "r") as f:
    #         collected_data = json.load(f)
    #     df_t_p = pd.DataFrame(collected_data)
    #     visualise_pk_per_t_1(df_t_p, n)
    #     visualise_pk_per_t_2(df_t_p, n)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Plot SpiderCat resource counts or benchmark results")
    parser.add_argument("--circuit-heatmaps", action="store_true",
                        help="Count flags and CNOTs directly from saved single-tree circuits")
    parser.add_argument("--max-n", type=int, default=100, help="Largest n for circuit heatmaps (default 100)")
    parser.add_argument("--max-t", type=int, default=11, help="Largest t for circuit heatmaps (default 11)")
    args = parser.parse_args()
    if args.circuit_heatmaps:
        for path in visualise_circuit_heatmaps(args.max_n, args.max_t):
            print(path)
    else:
        _visualise_benchmarks()
