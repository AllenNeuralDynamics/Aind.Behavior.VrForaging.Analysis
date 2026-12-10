# %%
from itertools import cycle
import re
import sys

sys.path.append("../src/")

import matplotlib.patches as mpatches
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
# Data processing toold
import pandas as pd
# Plotting libraries
import seaborn as sns
from matplotlib.gridspec import GridSpec
from matplotlib.ticker import FixedLocator, FuncFormatter
from matplotlib.lines import Line2D

def format_func(value, tick_number):
    return f"{value:.0f}"

color1='#d95f02'
color2='#1b9e77'
color3='#7570b3'
color4='#e7298a'
color5= 'yellow'
color6 = '#66a61e'
color7 = "#1e8ba6"
color8 = "#a61e1e"
color9 = "#271ea6"
color10 = "#225c64"

sns.set_context("talk")

import warnings

pd.options.mode.chained_assignment = None  # Ignore SettingWithCopyWarning
warnings.simplefilter(action="ignore", category=FutureWarning)
warnings.simplefilter("ignore", UserWarning)

def choose_palette(trial_summary: pd.DataFrame, condition: str = "reward_available"):
    """
    This function assigns a color palette to unique values in a specified column of a DataFrame.

    Parameters:
    trial_summary (pd.DataFrame): The DataFrame to process.
    condition (str, optional): The column in the DataFrame to assign colors to. Defaults to 'reward_available'.

    Returns:
    dict: A dictionary where keys are unique values from the 'condition' column and values are corresponding colors.
    """

    # Get unique values from the 'condition' column, sorted in ascending order
    strings = sorted(trial_summary[condition].unique(), reverse=False)

    # Create a color palette with as many colors as there are unique values in the 'condition' column
    palette = sns.color_palette("RdYlBu", n_colors=trial_summary[condition].nunique())

    # Set the first color to '#bc1626' and the last color to '#3a53a3'
    palette[0] = "#bc1626"
    palette[-1] = "#3a53a3"

    def assign_colors_sequential(strings, palette):
        """
        This function assigns colors to each unique value in 'strings' in a sequential manner.

        Parameters:
        strings (list): The list of unique values.
        palette (list): The list of colors.

        Returns:
        dict: A dictionary where keys are unique values from 'strings' and values are corresponding colors.
        """
        n = len(palette)
        return {string: palette[i % n] for i, string in enumerate(strings)}

    # Assign colors to unique values
    assigned_colors = assign_colors_sequential(strings, palette)

    return assigned_colors

def speed_traces_epochs(
    reward_sites,
    inter_site,
    inter_patch,
    encoder_data,
    mean: bool = False,
    single: bool = True,
    patch: int = 4,
    save=False,
):
    window = [-0.1, 1]
    colors_reward = ["#d73027", "#fdae61", "#abd9e9", "#4575b4"]
    n_col = 3

    trial_summary = pd.DataFrame()
    fig, ax = plt.subplots(1, n_col, figsize=(n_col * 4, 5), sharey=True)
    for j, dataframe in enumerate([inter_patch, inter_site, reward_sites]):
        for start_reward, row in dataframe.iterrows():
            trial_average = pd.DataFrame()
            if dataframe["label"].values[0] == "OdorSite":
                trial = encoder_data.loc[
                    start_reward + -0.9 : start_reward + 2, "filtered_velocity"
                ]
            else:
                trial = encoder_data.loc[
                    start_reward + window[0] : start_reward + window[1],
                    "filtered_velocity",
                ]

            trial.index -= start_reward

            trial_average["speed"] = trial.values
            trial_average["times"] = np.around(trial.index, 3)

            for column in dataframe.columns:
                trial_average[column] = np.repeat(row[column], len(trial.values))

            trial_summary = pd.concat([trial_summary, trial_average], ignore_index=True)

            if single:
                ax[j].plot(
                    trial.index,
                    trial.values,
                    color=colors_reward[int(row["reward_available"])],
                    linewidth=0.5,
                    alpha=0.5,
                )

        trial_summary["mouse"] = reward_sites["mouse"].values[0]
        trial_summary["session"] = reward_sites["session"].values[0]

        if mean:
            sns.lineplot(
                data=trial_summary.loc[
                    trial_summary.label == dataframe.label.unique()[0]
                ],
                hue="reward_available",
                x="times",
                y="speed",
                ax=ax[j],
                legend=False,
                ci=None,
                palette=colors_reward,
                linewidth=2,
            )

        ax[j].vlines(0, -15, 70, color="black", linestyle="solid", linewidth=0.5)

        ax[j].set_ylim(-15, 70)
        if dataframe["label"].values[0] == "Gap":
            ax[j].set_title("InterSite")
            ax[j].set_xlabel("Time after entering InterSite (s)")
            ax[j].hlines(
                5,
                window[0],
                window[1],
                color="black",
                linestyle="dashed",
                linewidth=0.5,
            )

        elif dataframe["label"].values[0] == "InterPatch":
            ax[j].set_title("InterPatch")
            ax[j].set_xlabel("Time after entering InterPatch (s)")
            ax[j].hlines(
                5,
                window[0],
                window[1],
                color="black",
                linestyle="dashed",
                linewidth=0.5,
            )

        else:
            ax[j].set_title("Site")
            ax[j].hlines(5, -1, 2, color="black", linestyle="dashed", linewidth=0.5)
            ax[j].set_xlabel("Time after odor onset (s)")

    ax[0].set_ylabel("Velocity (cm/s)")
    sns.despine()
    handles = [mpatches.Patch(color=colors_reward[i], label=f"{i}") for i in range(4)]

    ax[0].legend(
        handles=handles,
        ncol=2,
        title="Reward remaining \n in patch",
        loc="upper center",
        bbox_to_anchor=(0.5, 0.5),
    )
    plt.tight_layout()
    if save:
        save.figure(fig)
        plt.close(fig)
    else:
        plt.show()
        plt.close(fig)

def metrics_across_sessions(
    history: pd.DataFrame,
    current_session: str = None,
    mouse=None,
    fig=None,
    save=None,
    axes=None,
):
    """One page with the metrics of a mouse across its sessions: one point per session, in date order, the session of the
    report highlighted with a ring and the points colored by stage.
    history: one row per session with the columns date, session_folder, stage, water_collected_ul, total_stops, rewarded_stops,
        reward_rate, distance_m, intersite_peak_velocity, stopped_site_mean_velocity, total_patches_visited, disengaged_min,
        session_duration_min.
    current_session: session_folder of the session of the report.
    fig: figure or subfigure to draw in; by default it makes its own page.
    axes: optional 4x2 array of axes to draw in (to align them with other plots of the same page); fig is then that page.
    Thin axes whatever seaborn context the notebook set (e.g. 'talk' makes them very thick)."""
    thin = {"axes.linewidth": 0.8, "xtick.major.width": 0.8, "ytick.major.width": 0.8,
            "xtick.major.size": 3, "ytick.major.size": 3, "lines.markeredgewidth": 0.8}
    with plt.rc_context(thin):
        own_fig = fig is None
        if own_fig:
            fig = plt.figure(figsize=(8.5, 11), layout="constrained")

        history = history.copy()
        if len(history) == 0:
            fig.suptitle("No sessions to summarize")
            if own_fig and save:
                save.savefig(fig)
                plt.close(fig)
            return
        history["date"] = pd.to_datetime(history["date"])
        history = history.sort_values("date").reset_index(drop=True)

        # (title, [(column, legend label, color)]); the first color is used for the single-series panels
        dark, mid = "#444444", "#1b9e77"
        panels = [
            ("Water collected (ul)", [("water_collected_ul", None, dark)]),
            ("Stops", [("total_stops", "all stops", dark), ("rewarded_stops", "rewarded", mid)]),
            ("Rewarded stops (% of stops)", [("reward_rate", None, dark)]),
            ("Distance travelled (m)", [("distance_m", None, dark)]),
            ("Peak velocity in intersites (cm/s)", [("intersite_peak_velocity", None, dark)]),
            ("Mean velocity on stops (cm/s)", [("stopped_site_mean_velocity", None, dark)]),
            ("Patches visited (2+ sites)", [("total_patches_visited", None, dark)]),
            ("Disengagement (min into session)", [("disengaged_min", "disengaged (= session length if never)", "#d95f02"), ("session_duration_min", "session length", "#b3b3b3")]),
        ]

        stages = list(dict.fromkeys(history["stage"].fillna("Unknown")))
        stage_color = dict(zip(stages, plt.cm.tab10(np.arange(len(stages)) % 10)))
        recorded_session = history["ecephys"].fillna(False).astype(bool) if "ecephys" in history.columns else pd.Series(False, index=history.index)
        # first session on an ephys rig (name with "ephys") after sessions on other rigs: the vertical line goes just before it
        move_date = None
        if "rig" in history.columns:
            on_ephys = history["rig"].astype(str).str.contains("ephys", case=False, na=False).values
            first = np.argmax(on_ephys) if on_ephys.any() else None
            if first:  # not None and not 0 (nothing before it to move from)
                move_date = history["date"].iloc[first - 1] + (history["date"].iloc[first] - history["date"].iloc[first - 1]) / 2
        tailguard_session = history["tailguard"].fillna(False).astype(bool) if "tailguard" in history.columns else pd.Series(False, index=history.index)
        marker_of_session = pd.Series(np.where(recorded_session, "s", np.where(tailguard_session, "^", "o")), index=history.index)
        point_colors = [stage_color[st] for st in history["stage"].fillna("Unknown")]
        is_current = (history["session_folder"] == current_session).values if current_session is not None else np.zeros(len(history), bool)

        if axes is None:
            axes = fig.subplots(4, 2, sharex=True)
        else:
            axes = np.asarray(axes).reshape(4, 2)
            for ax in axes.ravel()[:-1]:
                ax.sharex(axes[-1, -1])
            for ax in axes[:-1].ravel():  # only the bottom row shows the dates (label_outer would also hide the y values of the right column)
                ax.tick_params(labelbottom=False)
        thresholds = {"Water collected (ul)": [(750, dark)], "Stops": [(300, dark), (150, mid)],
                      "Rewarded stops (% of stops)": [(35, dark), (60, dark)], "Distance travelled (m)": [(700, dark)],
                      "Peak velocity in intersites (cm/s)": [(40, dark)], "Mean velocity on stops (cm/s)": [(8, dark)],
                      "Patches visited (2+ sites)": [(30, dark), (150, dark)], "Disengagement (min into session)": [(45, "#d95f02")]}
        criteria = {"Water collected (ul)": [("water_collected_ul", 750)],
                    "Stops": [("total_stops", 300), ("rewarded_stops", 150)],
                    "Rewarded stops (% of stops)": [("reward_rate", 35), ("reward_rate", 60, "below")], "Distance travelled (m)": [("distance_m", 700)],
                    "Peak velocity in intersites (cm/s)": [("intersite_peak_velocity", 40)],
                    "Mean velocity on stops (cm/s)": [("stopped_site_mean_velocity", 8, "below")],
                    "Patches visited (2+ sites)": [("total_patches_visited", 30), ("total_patches_visited", 150, "below")],
                    "Disengagement (min into session)": [("disengaged_min", 45)]}
        ylims = {"Water collected (ul)": (500, 1500), "Stops": (0, 600), "Rewarded stops (% of stops)": (30, 100),
                 "Distance travelled (m)": (0, 1500), "Peak velocity in intersites (cm/s)": (0, 70),
                 "Mean velocity on stops (cm/s)": (0, 15), "Patches visited (2+ sites)": (0, 150),
                 "Disengagement (min into session)": (0, 70)}
        for ax, (title, series) in zip(axes.ravel(), panels):
            for column, label, color in series:
                if column not in history.columns:
                    continue
                y = pd.to_numeric(history[column], errors="coerce")
                if column == "disengaged_min" and "session_duration_min" in history.columns:
                    y = y.fillna(pd.to_numeric(history["session_duration_min"], errors="coerce"))  # never disengaged: at the session length
                ax.plot(history["date"], y, color=color if label else "#999999", linewidth=1, alpha=0.8, zorder=1, label=label)
                # circles; squares: sessions with an ecephys recording; triangles: tailguard in the notes (squares win if both)
                for marker in ("o", "s", "^"):
                    pick = (marker_of_session == marker).values
                    if not pick.any():
                        continue
                    colors_here = [c for c, keep in zip(point_colors, pick) if keep] if len(series) == 1 else color
                    ax.scatter(history["date"][pick], y[pick], c=colors_here, s=28 if marker == "o" else 34, marker=marker, zorder=2, edgecolor="none")
                    ring = pick & np.asarray(is_current)
                    if ring.any():
                        ax.scatter(history["date"][ring], y[ring], s=150, marker=marker, facecolor="none", edgecolor="black", linewidth=1.6, zorder=3)
            ax.set_title(title, loc="left", fontsize=10)
            if move_date is not None:
                ax.axvline(move_date, color="#333333", linestyle=":", linewidth=1.2, zorder=0)
            for spine in ax.spines.values():
                spine.set_linewidth(0.5)
            ax.tick_params(width=0.5, length=2.5)
            ax.set_ylim(*ylims[title])
            for level, line_color in thresholds.get(title, []):  # reference levels
                ax.axhline(level, color=line_color, linestyle="--", linewidth=1, alpha=0.7, zorder=0)
            if title in criteria:  # green tick: at least 7 of the last 10 sessions are graduation and meet every criterion of the panel
                last = history.iloc[-10:]
                met = last["stage"].eq("graduation")
                for column, level, *direction in criteria[title]:
                    values = pd.to_numeric(last[column], errors="coerce")
                    if column == "disengaged_min" and "session_duration_min" in last.columns:
                        values = values.fillna(pd.to_numeric(last["session_duration_min"], errors="coerce"))
                    met &= (values <= level) if direction else (values >= level)  # "below": lower is better
                if met.sum() >= 7:
                    ax.plot([0.955, 0.968, 0.985], [0.90, 0.86, 0.96], transform=ax.transAxes, color="#2ca02c", linewidth=3, solid_capstyle="round", clip_on=False)
            ax.tick_params(labelsize=8)
            if any(label for _, label, _ in series):
                ax.legend(fontsize=7, frameon=False, loc="best")
        for ax in axes[-1]:
            ax.tick_params(axis="x", rotation=45)
            for tick in ax.get_xticklabels():
                tick.set_ha("right")

        handles = [Line2D([0], [0], marker="o", linestyle="None", color=stage_color[st], label=str(st), markersize=6) for st in stages]
        if is_current.any():
            handles.append(Line2D([0], [0], marker="o", linestyle="None", markerfacecolor="none", markeredgecolor="black", markersize=10, label="this session"))
        if move_date is not None:
            handles.append(Line2D([0], [0], color="#333333", linestyle=":", linewidth=1.2, label="moved to ephys rig"))
        if tailguard_session.any():
            handles.append(Line2D([0], [0], marker="^", linestyle="None", color="#666666", markersize=6, label="tailguard"))
        if recorded_session.any():
            handles.append(Line2D([0], [0], marker="s", linestyle="None", color="#666666", markersize=6, label="ecephys recording"))
        fig.legend(handles=handles, loc="outside lower center", ncol=min(len(handles), 5), fontsize=8, frameon=False, title="Stage", title_fontsize=8)
        fig.suptitle(f"Mouse {mouse}: metrics across sessions" if mouse is not None else "Metrics across sessions", fontsize=13)
        sns.despine(fig=fig)

        if own_fig and save:
            save.savefig(fig)
            plt.close(fig)


def patch_type_history(
    patch_history: pd.DataFrame,
    current_session: str = None,
    mouse=None,
    n_sessions: int = 7,
    stage: str = "graduation",
    color_dict_label: dict = None,
    fig=None,
    save=None,
    n_rows: int = None,
    axes=None,
):
    """One page that compares the patch types over the last n_sessions sessions of one stage, as in the per-mouse report:
    x is the patch type, every session is one dot per patch type joined by a thin line (this session ringed), and the thick
    black line is the mean over the sessions. One panel per metric; the title of each panel has the paired t-test between
    odor_60 and odor_90 when both patch types are there.
    patch_history: one row per session and patch type with the columns session_folder, date, stage, patch_label,
        preward_leaving (P(reward) at the last stop of the patch), mean_stops (stops per patch visited), patches_visited
        (patches with at least one stop).
    current_session: session_folder of the session of the report.
    fig: figure or subfigure to draw in; by default it makes its own page."""
    own_fig = fig is None
    thin = {"axes.linewidth": 0.8, "xtick.major.width": 0.8, "ytick.major.width": 0.8,
            "xtick.major.size": 3, "ytick.major.size": 3, "lines.markeredgewidth": 0.8,
            "axes.labelsize": 10, "font.size": 10, "xtick.labelsize": 10, "ytick.labelsize": 9}
    with plt.rc_context(thin):
        if own_fig:
            fig = plt.figure(figsize=(8.5, 11), layout="constrained")
        data = patch_history.loc[patch_history["stage"] == stage].copy()
        if len(data) == 0:
            fig.suptitle(f"No {stage} sessions to summarize")
            if own_fig and save:
                save.savefig(fig)
                plt.close(fig)
            return
        data["date"] = pd.to_datetime(data["date"])
        sessions = data.groupby("session_folder")["date"].min().sort_values().iloc[-n_sessions:]
        data = data.loc[data["session_folder"].isin(sessions.index)]
        labels = order_patch_labels(data["patch_label"])
        fallback = cycle(["#d95f02", "#1b9e77", "#7570b3", "#e7298a", "#66a61e", "#1e8ba6"])
        colors = {label: (color_dict_label or {}).get(label) or next(fallback) for label in labels}
        max_patches = max(data["patches_visited"].max(), 1)
        dot_size = lambda n: 15 + 160 * n / max_patches  # as in the per-mouse report: the dot follows the patches behind it

        # (title, column, whether the size of the dots follows the patches visited)
        panels = [("P(reward) leaving", "preward_leaving", True, (0, 0.8)),
                  ("Stops per patch", "mean_stops", True, (0, 20)),
                  ("Patches visited", "patches_visited", False, (0, 50))]
        # n_rows: grid rows of the figure, so the panels have the height of the panels next to them (the rows left over stay empty)
        given_axes = axes is not None  # drawn in the axes of the page: no title of its own
        if axes is None:
            axes = fig.subplots(max(n_rows or 0, len(panels)), 1)
            for empty in axes[len(panels):]:
                empty.set_visible(False)
            axes = axes[:len(panels)]
        rng = np.random.default_rng(0)
        for ax, (title, column, sized, ylim) in zip(axes, panels):
            wide = data.pivot(index="session_folder", columns="patch_label", values=column).reindex(columns=labels)
            sizes = data.pivot(index="session_folder", columns="patch_label", values="patches_visited").reindex(columns=labels)
            for folder, values in wide.iterrows():
                have = [i for i, label in enumerate(labels) if pd.notna(values[label])]
                xs = np.array(have) + rng.uniform(-0.15, 0.15, len(have))
                ys = [values[labels[i]] for i in have]
                ax.plot(xs, ys, color="gray", linewidth=1, alpha=0.5, zorder=2)
                ax.scatter(xs, ys, color=[colors[labels[i]] for i in have], edgecolor="k", linewidth=0.5, zorder=3,
                           s=[dot_size(sizes.loc[folder, labels[i]]) if sized else 40 for i in have])
                if folder == current_session:
                    ax.scatter(xs, ys, s=[(dot_size(sizes.loc[folder, labels[i]]) if sized else 40) + 120 for i in have],
                               facecolor="none", edgecolor="black", linewidth=1.5, zorder=4)
            ax.plot(range(len(labels)), wide.mean().values, color="black", linewidth=3, zorder=5)
            ax.scatter(range(len(labels)), wide.mean().values, marker="D", s=90, color="white", edgecolor="black", linewidth=2, zorder=6)
            ax.set_xticks(range(len(labels)))
            ax.set_xticklabels(labels)
            ax.set_xlim(-0.5, len(labels) - 0.5)
            ax.set_ylabel(title, fontsize=8)
            for spine in ax.spines.values():
                spine.set_linewidth(0.5)
            ax.tick_params(width=0.5, length=2.5)
            ax.tick_params(labelsize=8)
            ax.set_ylim(*ylim)
            note = ""
            if "odor_60" in wide and "odor_90" in wide:
                pair = wide[["odor_60", "odor_90"]].dropna()
                if len(pair) >= 3:
                    from scipy import stats
                    p_value = stats.ttest_rel(pair["odor_60"], pair["odor_90"]).pvalue
                    stars = "***" if p_value < 0.001 else "**" if p_value < 0.01 else "*" if p_value < 0.05 else "n.s."
                    higher = pair["odor_90"].mean() > pair["odor_60"].mean()
                    # green tick: stops per patch must be significantly higher in 90 than in 60; the other two must not differ
                    enough_stops = pair["odor_60"].mean() > 2 and pair["odor_90"].mean() > 2  # more than 2 stops on average in both
                    if (p_value < 0.05 and higher and enough_stops) if column == "mean_stops" else p_value >= 0.05:
                        ax.plot([0.88, 0.91, 0.97], [0.88, 0.82, 0.96], transform=ax.transAxes, color="#2ca02c", linewidth=3,
                                solid_capstyle="round", clip_on=False)
                    note = f'paired t-test 60 vs 90: p{"<0.001" if p_value < 0.001 else f"={p_value:.3f}"} {stars} (n={len(pair)})'
                else:
                    note = f"paired t-test 60 vs 90: n={len(pair)} (too few)"
            ax.set_title(note.replace(": p", ":\np"), fontsize=8)
        which = "all" if len(sessions) == 1 else f"last {len(sessions)}"
        if given_axes:
            axes[-1].set_xlabel("Patch type", fontsize=8)
            axes[0].set_title(f"Last {len(sessions)} {stage} sessions\n" + axes[0].get_title(), fontsize=8)
        else:
            axes[-1].set_xlabel("Patch type   (a dot per session, ring: this session, black: mean over sessions)")
        if not given_axes:
          fig.suptitle(f"Mouse {mouse}: {which} {stage} sessions, engaged patches"
                       if mouse is not None else f"{which.capitalize()} {stage} sessions, engaged patches", fontsize=11)
        sns.despine(fig=fig)

    if own_fig and save:
        save.savefig(fig)
        plt.close(fig)


def segmented_raster_vertical(
    reward_sites: pd.DataFrame,
    color_dict_label: dict = None,
    save=False,
    show_disengagement: bool = True,
):
    # show_disengagement: dashed line where the engaged part of the session ends (needs the 'engaged' column of reward_sites)
    import colorsys

    def get_base_label(label):
        if re.fullmatch(r'odor_\d+', str(label)):  # odor_90 / odor_60 / odor_0 are different patches: keep the whole label
            return label
        return label.split('_')[0] if '_' in str(label) else label

    def generate_fallback_colors(n):
        fallback = []
        hue_step = 1.0 / (n + 1)
        for i in range(n):
            r, g, b = colorsys.hsv_to_rgb((i * hue_step) % 1.0, 0.65, 0.85)
            fallback.append(f"#{int(r*255):02x}{int(g*255):02x}{int(b*255):02x}")
        return fallback

    # Drop rows with NaN in critical columns
    reward_sites = reward_sites.dropna(subset=['patch_number', 'site_number', 'block', 'patch_label'])
    reward_sites['patch_number'] = reward_sites['patch_number'].astype(int)
    reward_sites['site_number'] = reward_sites['site_number'].astype(int)
    reward_sites['block'] = reward_sites['block'].astype(int)

    is_reversal = reward_sites.block.nunique() > 1

    # --- Color setup: keyed by base patch_label ---
    _color_pool_list = [color1, color2, color3, color4, color5, color6, color7, color8, color9, color10]

    if color_dict_label is None:
        unique_base_patch_labels = pd.Series(reward_sites["patch_label"].unique()).apply(get_base_label).unique()
        overflow = len(unique_base_patch_labels) - len(_color_pool_list)
        if overflow > 0:
            _color_pool_list += generate_fallback_colors(overflow)
        _color_pool = cycle(_color_pool_list)
        color_dict_label = {label: next(_color_pool) for label in unique_base_patch_labels}

    # --- Marker/offset setup: keyed by base odor_label (only for reversal) ---
    if is_reversal:
        available_markers = ['^', 's', 'X', 'P', 'D', '*', 'o', 'v', '>']
        available_offsets = [-0.25, -0.5, -0.75, -1.0, -1.25]
        unique_base_odors = reward_sites["odor_label"].apply(get_base_label).unique()
        marker_dict_label = {
            odor: available_markers[i % len(available_markers)]
            for i, odor in enumerate(unique_base_odors)
        }
        y_offset_dict = {
            odor: available_offsets[i % len(available_offsets)]
            for i, odor in enumerate(unique_base_odors)
        }

    # --- Shared bar color logic ---
    def get_bar_color(row, is_reversal):
        if row["is_reward"] == 1 and row["is_choice"]:
            return "steelblue"
        elif row["is_reward"] == 0 and row["is_choice"]:
            if is_reversal:
                if row['patch_label'] == 'N':
                    return "crimson"
                elif row['patch_label'] == 'D' and row['site_number'] >= 3:
                    return "crimson"
                elif row['patch_label'] == 'S' and row['site_number'] >= 1:
                    return "crimson"
                return "pink"
            else:
                if row["reward_available"] == 0 or row["reward_probability"] <= 0:
                    return "crimson"
                return "pink"
        else:
            if is_reversal:
                if row['patch_label'] == 'N':
                    return "black"
                elif row['patch_label'] == 'D' and row['site_number'] >= 3:
                    return "black"
                elif row['patch_label'] == 'S' and row['site_number'] >= 1:
                    return "black"
                return "lightgrey"
            else:
                if row["reward_available"] == 0 or row["reward_probability"] <= 0:
                    return "black"
                return "lightgrey"

    # --- Layout ---
    patch_number = len(reward_sites.patch_number.unique())

    if is_reversal:
        group_col = "odor_label"
        reward_sites['_base_odor'] = reward_sites['odor_label'].apply(get_base_label)
        group_col_bottom = '_base_odor'
        number_groups = len(reward_sites[group_col_bottom].unique())
        list_counts = [
            reward_sites.loc[reward_sites[group_col_bottom] == g].patch_number.nunique()
            for g in reward_sites[group_col_bottom].unique()
        ]
    else:
        group_col = "patch_label"
        group_col_bottom = "patch_label"
        number_groups = len(reward_sites[group_col].unique())
        list_counts = [
            reward_sites.loc[reward_sites[group_col] == g].patch_number.nunique()
            for g in reward_sites[group_col].unique()
        ]

    grid = (np.array(list_counts) / patch_number) * number_groups
    width = max(patch_number / 8, 18)

    fig = plt.figure(figsize=(width, 10))
    gs = GridSpec(2, number_groups, width_ratios=grid)

    # --- Top panel ---
    for index, row in reward_sites.iterrows():
        ax1 = plt.subplot(gs[0, 0:number_groups])
        color = get_bar_color(row, is_reversal)

        ax1.bar(
            int(row["patch_number"]),
            bottom=row["site_number"],
            height=1, width=1,
            color=color, edgecolor="darkgrey", linewidth=0.5,
        )
        ax1.set_xlim(-1, max(reward_sites.patch_number) + 1)
        ax1.set_xlabel("Patch number")
        ax1.set_ylabel("Site number")

        if is_reversal:
            ax1.scatter(
                row["patch_number"],
                y_offset_dict.get(get_base_label(row["odor_label"]), -0.25),  # offset by odor
                color=color_dict_label.get(get_base_label(row["patch_label"]), 'grey'),  # color by patch type
                marker=marker_dict_label.get(get_base_label(row["odor_label"]), 'o'),    # marker by odor
                s=35, edgecolor="black", linewidth=0.0,
            )
        else:
            ax1.scatter(
                row["patch_number"], -0.25,
                color=color_dict_label.get(get_base_label(row["patch_label"]), 'grey'),
                marker="^", s=35, edgecolor="black", linewidth=0.0,
            )

    # Block change lines on top panel
    if is_reversal:
        change_indices = reward_sites.loc[reward_sites.block.diff() != 0, 'patch_number'].values[1:]
        for ci in change_indices:
            ax1.axvline(ci - 0.5, color='black', linestyle='--')
    else:
        if reward_sites.block.nunique() > 1:
            change_index = reward_sites[reward_sites.block.diff() != 0]['patch_number'].values[1]
            ax1.axvline(change_index - 0.5, color='black', linestyle='--')

    # Inferred disengagement: between the last engaged patch and the first patch of the disengaged streak
    if show_disengagement and 'engaged' in reward_sites.columns:
        engaged = reward_sites.groupby('patch_number')['engaged'].first().astype(bool)
        if (~engaged).any():
            engaged_patches = engaged.index[engaged]
            disengaged_x = (engaged_patches.max() if len(engaged_patches) else engaged.index.min() - 1) + 0.5
            ax1.axvline(disengaged_x, color='black', linestyle='--', linewidth=1.2)
            ax1.text(disengaged_x, 1.0, ' inferred disengagement', transform=ax1.get_xaxis_transform(),
                     ha='left', va='top', fontsize=9)

    ax1.set_ylim(-1, max(reward_sites.site_number) + 1)

    # --- Legend ---
    bar_handles = [
        mpatches.Patch(color="steelblue", label="Harvest, rewarded"),
        mpatches.Patch(color="crimson", label="Harvest, no reward, depleted"),
        mpatches.Patch(color="pink", label="Harvest, no reward, probabilistic"),
        mpatches.Patch(color="lightgrey", label="Leave, not depleted"),
        mpatches.Patch(color="black", label="Leave, depleted"),
    ]

    if is_reversal:
        # Markers represent odor type
        odor_handles = [
            Line2D([0], [0],
                   marker=marker_dict_label.get(odor, 'o'),
                   linestyle='None',
                   color='black', markerfacecolor='black',
                   label=odor, markersize=8)
            for odor in unique_base_odors
        ]
        # Colors represent patch type
        patch_handles = [
            Line2D([0], [0],
                   marker='o', linestyle='None', color='w',
                   markerfacecolor=color_dict_label.get(label, 'grey'),
                   markeredgecolor='black',
                   label=label, markersize=8)
            for label in pd.Series(reward_sites["patch_label"].unique()).apply(get_base_label).unique()
        ]
        legend_handles = odor_handles + patch_handles + bar_handles
    else:
        legend_handles = [
            mpatches.Patch(
                color=color_dict_label.get(get_base_label(label), 'grey'),
                label=str(label)
            )
            for label in reward_sites["patch_label"].unique()
        ] + bar_handles

    # --- Bottom panels ---
    unique_groups = reward_sites[group_col_bottom].unique()
    axes = [plt.subplot(gs[1, i]) for i in range(number_groups)]

    for ax, group_val in zip(axes, unique_groups):
        selected_sites = reward_sites[reward_sites[group_col_bottom] == group_val]
        previous_patch = None
        value = 0

        if is_reversal:
            # Track patch positions for block change lines
            patch_positions = []
            for pn in selected_sites['patch_number'].unique():
                block = selected_sites[selected_sites['patch_number'] == pn]['block'].iloc[0]
                patch_positions.append((value, block))
                value += 1

            for i in range(1, len(patch_positions)):
                val_prev, block_prev = patch_positions[i - 1]
                val_curr, block_curr = patch_positions[i]
                if block_curr != block_prev:
                    ax.axvline(val_curr + 0.5, color='black', linestyle='--')
                    for offset, block in zip([-1, 1], [block_prev, block_curr]):
                        label_data = selected_sites[selected_sites['block'] == block]['patch_label'].unique()
                        if len(label_data):
                            ypos = (reward_sites.site_number.max() + 1) * 0.75
                            ax.text(
                                val_curr + offset, ypos,
                                s=get_base_label(label_data[0])[0].upper(),
                                color=color_dict_label.get(get_base_label(label_data[0]), 'grey'),
                                ha='right' if offset < 0 else 'left',
                                fontsize=9
                            )
        else:
            if selected_sites.block.nunique() > 1:
                change_index = selected_sites[
                    selected_sites.block == selected_sites.block.unique()[0]
                ].patch_number.nunique()
                ax.axvline(change_index, color='black', linestyle='--')

        value = 0
        previous_patch = None
        for _, row in selected_sites.iterrows():
            if row['patch_number'] != previous_patch:
                value += 1
                previous_patch = row['patch_number']

            color = get_bar_color(row, is_reversal)
            ax.bar(
                value, bottom=row["site_number"],
                height=1, width=1,
                color=color, edgecolor="darkgrey", linewidth=0.5,
            )

        if not is_reversal:
            ax.set_title(group_val, color=color_dict_label.get(get_base_label(group_val), 'grey'))

        # Same line in the per-type panels, where the patches of the type are counted 1, 2, 3...
        if show_disengagement and 'engaged' in selected_sites.columns:
            patch_engaged = selected_sites.groupby('patch_number')['engaged'].first().astype(bool)
            if (~patch_engaged).any():
                ax.axvline(patch_engaged.sum() + 0.5, color='black', linestyle='--', linewidth=1.2)

        ax.set_xlim(-1, value + 2)
        ax.set_ylim(-0.5, reward_sites.site_number.max() + 1)
        ax.set_xlabel("Patch #", fontsize=9)
        ax.tick_params(axis='x', labelsize=8)

        # Only show y-axis on leftmost panel
        if ax == axes[0]:
            ax.set_ylabel("Site number")
        else:
            ax.set_yticks([])

    fig.legend(
        handles=legend_handles,
        loc='upper right',
        bbox_to_anchor=(1.0, 0.95),
        fontsize=10, ncol=1,
        bbox_transform=fig.transFigure
    )
    fig.tight_layout(rect=[0, 0, 0.82, 1])
    sns.despine()

    if save:
        save.savefig(fig, bbox_inches="tight")
        plt.close(fig)
    else:
        plt.show()
    plt.close(fig)

def speed_traces_value(
    trial_summary: pd.DataFrame,
    mouse: str,
    session: str,
    condition: str = "reward_available",
    window=(-1, 3),
    save=False,
):

    n_odors = len(trial_summary.patch_label.unique())
    print(n_odors)
    fig, ax = plt.subplots(
        n_odors, 5, figsize=(18, n_odors * 5), sharex=True, sharey=True
    )
    colors = ["crimson", "darkgreen"]
    for j in range(n_odors):
        if n_odors == 1:
            ax1 = ax
        else:
            ax1 = ax[j]
        ax1[0].set_ylabel("Velocity (cm/s)")

        for i in [0, 1, 2, 3, 4]:
            if n_odors == 1:
                ax[i].set_xlabel("Time after odor onset (s)")
            else:
                ax[-1, i].set_xlabel("Time after odor onset (s)")

            ax1[i].set_ylim(-10, 80)
            ax1[i].set_xlim(window)
            ax1[i].hlines(
                5, window[0], window[1], color="black", linewidth=1, linestyles=":"
            )
            ax1[i].fill_betweenx(
                np.arange(-10, 80, 0.1),
                window[0],
                0,
                color="#808080",
                alpha=0.5,
                linewidth=0,
            )

    for i in trial_summary.is_choice.unique():
        assigned_colors = choose_palette(trial_summary, condition=condition)
        i = int(i)
        for j, patch_label in enumerate(trial_summary.patch_label.unique()):
            if n_odors == 1:
                ax1 = ax
            else:
                ax1 = ax[j]

            df_results = (
                trial_summary.loc[
                    (trial_summary.patch_label == patch_label)
                    & (trial_summary.is_choice == i)
                ]
                .groupby([condition, "odor_sites", "times"])[["speed"]]
                .mean()
                .reset_index()
            )

            if df_results.empty:
                continue

            sns.lineplot(
                x="times",
                y="speed",
                data=df_results,
                hue=condition,
                palette=assigned_colors,
                ci=None,
                legend=False,
                ax=ax1[i + 2],
            )
            for site in df_results.odor_sites.unique():
                plot_df = df_results.loc[df_results.odor_sites == site]
                sns.lineplot(
                    x="times",
                    y="speed",
                    data=plot_df,
                    color=assigned_colors[plot_df["reward_probability"].unique()[0]],
                    legend=False,
                    linewidth=0.5,
                    alpha=0.5,
                    ax=ax1[i],
                )

            sns.lineplot(
                x="times",
                y="speed",
                data=df_results,
                color=colors[i],
                palette=assigned_colors,
                ci=("sd"),
                ax=ax1[4],
            )

            ax1[2].set_title(f"Patch {patch_label} ")

            if i == 1:
                ax1[i].text(1.2, 75, "Stopped", fontsize=12)
                ax1[i + 2].text(1.2, 75, "Stopped", fontsize=12)
            else:
                ax1[i].text(1.2, 75, "Not stopped", fontsize=12)
                ax1[i + 2].text(1.2, 75, "Not stopped", fontsize=12)

    sns.despine()
    plt.suptitle(str(mouse) + "_" + str(session))
    plt.tight_layout()

    if save != False:
        save.savefig(fig)
        plt.close(fig)

def speed_traces_efficient(
    trial_summary: pd.DataFrame,
    mouse,
    session,
    patch: str = "all",
    window: tuple = (-1, 3),
    save=False,
    color_dict_label: dict = None,
):
    """Plots the speed traces for each stopping condition.
    Third row: stops on the first site of a patch vs stops on the other sites of the patch.
    The thick black line in every plot is the median across trials (the colored lines on the right are mean +/- sd).
    Last row: one plot per odor type (patch label) with the first site of every patch, stopped or not, only in the
    engaged part of the session (trial_summary['engaged'], if the column exists).
    color_dict_label: color of each patch label for the last row (orange, green, purple in order if missing).
    In the last row the traces fade from the patch color (earliest patches) to grey (latest patches)."""

    if patch != "all":
        reward_sites = reward_sites.loc[reward_sites["patch_label"] == patch]

    colors = ["crimson", "darkgreen"]

    # First site of every patch in the engaged part of the session, one plot per odor type
    first_sites = trial_summary.loc[trial_summary.site_number == 0]
    if "engaged" in first_sites.columns:
        first_sites = first_sites.loc[first_sites["engaged"].astype(bool)]
    # The odor type is the patch label; traces without it (columns not kept by trial_collection) fall back to the odor label
    type_col = next((c for c in ("patch_label", "odor_label") if c in first_sites.columns), None)
    odor_types = order_patch_labels(first_sites[type_col]) if type_col else []
    n_odor = max(len(odor_types), 1)

    fig = plt.figure(figsize=(12, 15.5), layout="constrained")
    outer = fig.add_gridspec(2, 1, height_ratios=[3, 1])
    top_grid = outer[0].subgridspec(3, 3)
    bottom_grid = outer[1].subgridspec(1, max(n_odor, 3))  # at least 3 columns: with fewer odors the plots keep the width of the columns above
    ax = np.empty((3, 3), dtype=object)
    for r in range(3):
        for c in range(3):
            ax[r][c] = fig.add_subplot(
                top_grid[r, c],
                sharex=None if (r, c) == (0, 0) else ax[0][0],
                sharey=None if (r, c) == (0, 0) else ax[0][0],
            )
            ax[r][c].tick_params(labelbottom=(r == 2), labelleft=(c == 0))
    fallback_colors = ["#d95f02", "#1b9e77", "#7570b3"]  # orange, green, purple
    bottom_ax = [
        fig.add_subplot(bottom_grid[0, k], sharex=ax[0][0], sharey=ax[0][0]) for k in range(n_odor)
    ]

    for j in [0, 1, 2]:
        ax[j][0].set_ylabel("Velocity (cm/s)")
        ax[2][j].set_xlabel("Time after odor onset (s)")

        for i in [0, 1]:
            ax[j][i].set_ylim(-10, 80)
            ax[j][i].set_xlim(window)

            ax[j][i].hlines(
                8, window[0], window[1], color="black", linewidth=1, linestyles=":"
            )
            ax[j][i].fill_betweenx(
                np.arange(-10, 80, 0.1), -2, 0, color="#808080", alpha=0.2, linewidth=0
            )

            if i == 0:  # the right-hand panel is shared by both loop passes: draw its shading and threshold once
                ax[j][2].fill_betweenx(
                    np.arange(-10, 80, 0.1), -2, 0, color="#808080", alpha=0.2, linewidth=0
                )
                ax[j][2].hlines(
                    8, window[0], window[1], color="black", linewidth=1, linestyles=":"
                )

    for collected_label in [0, 1]:
        for i, selected_trials in trial_summary.loc[
            trial_summary.is_choice == collected_label
        ].groupby("odor_sites"):
            ax[0][collected_label].plot(
                "times",
                "speed",
                data=selected_trials,
                color="black",
                alpha=0.3,
                linewidth=0.5,
            )

        selected_trials = (
            trial_summary.loc[trial_summary.is_choice == collected_label]
            .groupby("times")["speed"]
            .median()
            .reset_index()
        )
        ax[0][collected_label].plot(
            "times", "speed", data=selected_trials, color="black", linewidth=3
        )

        if collected_label == 1:
            ax[0][collected_label].set_title(" Stopped", color=colors[collected_label])
        else:
            ax[0][collected_label].set_title(
                " Not Stopped", color=colors[collected_label]
            )

        sns.lineplot(
            x="times",
            y="speed",
            data=trial_summary.loc[(trial_summary.is_choice == collected_label)],
            color=colors[collected_label],
            ax=ax[0][2],
            errorbar=("sd"),
            linewidth=2,
        )

        # ---------- water collection or not
        plot_df = trial_summary.loc[
            (trial_summary.is_reward == collected_label)
            & (trial_summary.is_choice == 1)
        ]
        for i, selected_trials in plot_df.groupby("odor_sites"):
            ax[1][collected_label].plot(
                "times",
                "speed",
                data=selected_trials,
                color="black",
                alpha=0.3,
                linewidth=0.5,
            )

        selected_trials = plot_df.groupby("times")["speed"].median().reset_index()
        ax[1][collected_label].plot(
            "times", "speed", data=selected_trials, color="black", linewidth=3
        )

        if collected_label == 1:
            ax[1][collected_label].set_title(
                " Rewarded stop", color=colors[collected_label]
            )
        else:
            ax[1][collected_label].set_title(
                " No reward stop", color=colors[collected_label]
            )

        sns.lineplot(
            x="times",
            y="speed",
            data=plot_df,
            color=colors[collected_label],
            ax=ax[1][2],
            errorbar=("sd"),
            linewidth=2,
        )

        # ------------ stops on the first site vs on the other sites of the patch (left: first site, right: other sites)
        is_first_site = trial_summary.site_number == 0
        plot_df = trial_summary.loc[
            (trial_summary.is_choice == 1)
            & (~is_first_site if collected_label == 1 else is_first_site)
        ]
        for i, selected_trials in plot_df.groupby("odor_sites"):
            ax[2][collected_label].plot(
                "times",
                "speed",
                data=selected_trials,
                color="black",
                alpha=0.3,
                linewidth=0.5,
            )

        selected_trials = plot_df.groupby("times")["speed"].median().reset_index()
        ax[2][collected_label].plot(
            "times", "speed", data=selected_trials, color="black", linewidth=3
        )

        if collected_label == 1:
            ax[2][collected_label].set_title(
                " Stop, other sites", color=colors[collected_label]
            )
        else:
            ax[2][collected_label].set_title(
                " Stop, first site", color=colors[collected_label]
            )

        sns.lineplot(
            x="times",
            y="speed",
            data=plot_df,
            color=colors[collected_label],
            ax=ax[2][2],
            errorbar=("sd"),
            linewidth=2,
        )

    # ------------ last row: first site of each patch (engaged part), one plot per odor type
    for k, bax in enumerate(bottom_ax):
        bax.set_xlim(window)
        bax.set_ylim(-10, 80)
        bax.fill_betweenx(np.arange(-10, 80, 0.1), -2, 0, color="#808080", alpha=0.2, linewidth=0)
        bax.hlines(8, window[0], window[1], color="black", linewidth=1, linestyles=":")
        bax.set_xlabel("Time after odor onset (s)")
        bax.tick_params(labelleft=(k == 0))
        if k == 0:
            bax.set_ylabel("Velocity (cm/s)")
            bax.text(0.98, 0.97, "color = earlier, grey = later patches", transform=bax.transAxes, ha="right", va="top", fontsize=8, color="dimgrey")
        if not odor_types:
            bax.set_title("No engaged first sites" if type_col else "No patch_label / odor_label column")
            continue
        label = odor_types[k]
        color = (color_dict_label or {}).get(label, fallback_colors[k % len(fallback_colors)])
        plot_df = first_sites.loc[first_sites[type_col] == label]
        # Full color (early) to grey (late): the first trace has the patch color, the last one is grey
        base = np.array(mcolors.to_rgb(color))
        dark, light = base, np.array(mcolors.to_rgb("0.75"))
        trials = list(plot_df.groupby("odor_sites"))  # sorted by odor_sites, i.e. in the order they happened
        for t, (_, selected_trials) in enumerate(trials):
            fraction = t / (len(trials) - 1) if len(trials) > 1 else 0
            bax.plot("times", "speed", data=selected_trials, color=dark + (light - dark) * fraction, alpha=0.9, linewidth=0.8)
        median_trace = plot_df.groupby("times")["speed"].median().reset_index()
        bax.plot("times", "speed", data=median_trace, color="black", linewidth=3)
        bax.set_title(f"{label}\nfirst site, engaged (n={plot_df['odor_sites'].nunique()})", color=color, fontsize=10)

    sns.despine(fig=fig)
    fig.suptitle(str(mouse) + "_" + str(session) + "_" + patch)

    if save != False:
        save.savefig(fig, bbox_inches="tight")
        plt.close(fig)

def order_patch_labels(labels):
    """Patch labels in plotting order: from odor_90 to odor_0 when the patches are named by reward probability, otherwise as they appear."""
    labels = list(pd.Series(list(labels)).dropna().unique())
    if labels and all(re.fullmatch(r'odor_\d+', str(label)) for label in labels):
        return sorted(labels, key=lambda label: int(str(label).split('_')[1]), reverse=True)
    return labels


def preward_estimates(
    reward_sites,
    minimum_size: int = 2,
    color_dict_label: dict = None,
    save: bool = False,
    fig=None,
):
    """Per patch: total reward collected, total stops and P(reward) when leaving, one point per patch with the mean and s.e.m.
    Only the patches where the mouse stopped at least once are included; odor_90 -> odor_0 when the patches are named like that.
    fig: figure or subfigure to draw in (to put several plots in one page); by default it makes its own figure."""
    own_fig = fig is None

    if color_dict_label is None:
        unique_labels = reward_sites["patch_label"].unique()
        _color_pool = cycle([color1, color2, color3, color4, color5, color6, color7, color8, color9])
        color_dict_label = {label: next(_color_pool) for label in unique_labels}
        
    summary = reward_sites.groupby(["patch_number", "patch_label"]).agg(
        {
            "is_reward": "sum",
            "is_choice": "sum",
            "site_number": "count",
            "reward_probability": "min",
        }
    )

    summary = summary.loc[(summary.site_number > minimum_size) & (summary.is_choice >= 1)]  # patches with at least one stop
    summary = summary.rename(columns={"site_number": "sites_travelled"})
    summary["total_stops"] = summary["is_choice"]
    summary.reset_index(inplace=True)
    order = order_patch_labels(summary.patch_label)

    if own_fig:
        fig = plt.figure(figsize=(12, 5))
    rng = np.random.default_rng(0)
    for k, (column, ylabel) in enumerate([
        ("is_reward", "Total reward collected"),
        ("total_stops", "Total stops"),
        ("reward_probability", "P(reward) when leaving"),
    ]):
        ax = fig.add_subplot(1, 3, k + 1)
        for x, label in enumerate(order):
            values = summary.loc[summary.patch_label == label, column].dropna().values.astype(float)
            if len(values) == 0:
                continue
            color = color_dict_label.get(label, "grey")
            ax.scatter(x + rng.uniform(-0.25, 0.25, len(values)), values, s=18, color=color, alpha=0.45,
                       edgecolor="none", zorder=1)
            sem = values.std(ddof=1) / np.sqrt(len(values)) if len(values) > 1 else 0
            ax.errorbar(x, values.mean(), yerr=sem, fmt="o", color=color, markersize=9, markeredgecolor="black",
                        markeredgewidth=1.2, ecolor="black", elinewidth=2, capsize=5, zorder=3)
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels(order, rotation=45)
        ax.set_xlim(-0.6, len(order) - 0.4)
        ax.set_ylabel(ylabel)
        ax.set_xlabel("Initial P(reward)")

    sns.despine(fig=fig)
    if not own_fig:
        return
    plt.tight_layout()

    if save != False:
        save.savefig(fig)
        plt.close(fig)
    else:
        plt.show()
        plt.close(fig)

def velocity_traces_odor_entry(
    trial_summary,
    window: tuple = (-0.5, 2),
    max_range: int = 60,
    color_dict_label: dict = None,
    mean: bool = False,
    save: bool = False,
):
    
    if color_dict_label is None:
        unique_labels = trial_summary["patch_label"].unique()
        _color_pool = cycle([color1, color2, color3, color4, color5, color6, color7, color8, color9])
        color_dict_label = {label: next(_color_pool) for label in unique_labels}
        
    """Plots the speed traces for each odor label condition"""
    n_odors = trial_summary.patch_label.unique()
    
    fig, ax1 = plt.subplots(
        1, len(n_odors), figsize=(len(n_odors) * 3.5, 4), sharex=True, sharey=True
    )

    for j, patch_label in enumerate(n_odors):
        if len(n_odors) != 1:
            ax = ax1[j]
            ax1[0].set_ylabel("Velocity (cm/s)")
        else:
            ax = ax1
            ax.set_ylabel("Velocity (cm/s)")

        ax.set_xlabel("Time after odor onset (s)")
        ax.set_title(f"Patch {patch_label}")
        ax.set_ylim(-13, max_range)
        ax.set_xlim(window)
        ax.hlines(
            5, window[0], window[1], color="black", linewidth=1, linestyles="dashed"
        )
        ax.fill_betweenx(
            np.arange(-20, max_range, 0.1),
            0,
            window[1],
            color=color_dict_label[patch_label],
            alpha=0.5,
            linewidth=0,
        )
        ax.fill_betweenx(
            np.arange(-20, max_range, 0.1),
            window[0],
            0,
            color="grey",
            alpha=0.3,
            linewidth=0,
        )

        df_results = (
            trial_summary.loc[
                (trial_summary.patch_label == patch_label)
                & (trial_summary.site_number == 0)
            ]
            .groupby(["odor_sites", "times", "patch_label"])[["speed"]]
            .median()
            .reset_index()
        )

        if df_results.empty:
            continue

        sns.lineplot(
            x="times",
            y="speed",
            data=df_results,
            hue="odor_sites",
            palette=["black"] * df_results["odor_sites"].nunique(),
            legend=False,
            linewidth=0.4,
            alpha=0.4,
            ax=ax,
        )

        if mean:
            sns.lineplot(
                x="times",
                y="speed",
                data=df_results,
                color="black",
                ci=None,
                legend=False,
                linewidth=2,
                ax=ax,
            )

    sns.despine()
    plt.tight_layout()
    if save != False:
        save.savefig(fig)
    else:
        plt.show()

    plt.close(fig)

def summary_withinsession_values(reward_sites, 
                                 color_dict_label: dict = None, 
                                 save=None,
                                 fig=None,
                                 show_disengagement: bool = True):
    # fig: figure or subfigure to draw in (several plots in one page); by default it makes its own figure
    # show_disengagement: dashed line where the engaged part of the session ends (needs the 'engaged' column of reward_sites)
    own_fig = fig is None

    if color_dict_label is None:
        unique_labels = reward_sites["patch_label"].unique()
        _color_pool = cycle([color1, color2, color3, color4, color5, color6, color7, color8, color9])
        color_dict_label = {label: next(_color_pool) for label in unique_labels}

    if own_fig:
        fig, ax = plt.subplots(3,2,figsize=(16,10), sharex=True)
    else:
        ax = fig.subplots(3, 2, sharex=True)

    df = reward_sites.groupby(['patch_number', 'patch_label']).agg({'reward_probability':'min','site_number':'max', "is_choice": 'sum', 'is_reward': 'sum', 'consecutive_rewards': 'max', 'cumulative_failures': 'max', 'consecutive_failures': 'max'}).reset_index()

    ax[0][0].set_ylabel('P(reward) \n when leaving')            
    ax[0][0].set_ylim(-0.1,1.1)

    # df = df.groupby(['patch_number','odor_label']).agg({'site_number':'sum', 'reward_probability':'mean'}).reset_index()      
    sns.scatterplot(df, x='patch_number', size="site_number", hue='patch_label', sizes=(30, 500), y='reward_probability', ax=ax[0][0], palette=color_dict_label,  legend=False)
    ax[0][0].set_ylabel('P(reward) \n when leaving')            
    ax[0][0].set_ylim(-0.1,1.1)

    sns.scatterplot(df, x='patch_number', hue='patch_label', sizes=(30, 500), y='is_choice', ax=ax[0][1], palette=color_dict_label,  legend=False)
    ax[0][1].set_ylabel('Total stops')            

    sns.scatterplot(df, x='patch_number', size="site_number", hue='patch_label', sizes=(30, 500), y='consecutive_rewards', ax=ax[1][0], palette=color_dict_label,  legend=False)
    ax[1][0].set_ylabel('Consecutive rewards')            

    sns.scatterplot(df, x='patch_number', size="site_number", hue='patch_label', sizes=(30, 500), y='is_reward', ax=ax[1][1], palette=color_dict_label,  legend=False)
    ax[1][1].set_ylabel('Cumulative rewards')            

    sns.scatterplot(df, x='patch_number', size="site_number", hue='patch_label', sizes=(30, 500), y='cumulative_failures', ax=ax[2][0], palette=color_dict_label,  legend=False)
    ax[2][0].set_ylabel('Cumulative failures')            

    sns.scatterplot(df, x='patch_number', size="site_number", hue='patch_label', sizes=(30, 500), y='consecutive_failures', ax=ax[2][1], palette=color_dict_label,  legend=False)
    ax[2][1].set_ylabel('Consecutive failures')            

    ax[2][0].set_xlabel('Patch number')
    ax[2][1].set_xlabel('Patch number')

    # Inferred disengagement: the line goes between the last engaged patch and the first patch of the disengaged streak
    if show_disengagement and 'engaged' in reward_sites.columns:
        engaged = reward_sites.groupby('patch_number')['engaged'].first().astype(bool)
        if (~engaged).any():
            engaged_patches = engaged.index[engaged]
            line_x = (engaged_patches.max() if len(engaged_patches) else engaged.index.min() - 1) + 0.5
            for k, row_axes in enumerate(ax):
                for axis in row_axes:
                    axis.axvline(line_x, color='black', linestyle='--', linewidth=1.2, zorder=0)
            ax[0][0].text(line_x, 1.0, ' inferred disengagement', transform=ax[0][0].get_xaxis_transform(),
                          ha='left', va='top', fontsize=9)

    sns.despine(fig=fig)
    if not own_fig:
        return
    plt.tight_layout()
    if save:
        save.savefig(fig)
        plt.close(fig)
    else:
        plt.show()
        
def trial_collection(
    reward_sites: pd.DataFrame,
    continuous_data: pd.DataFrame,
    aligned: str = 'index',
    cropped_to_length: str = 'window',
    window: list = [-0.5, 2],
    taken_col: str = "filtered_velocity",
    continuous: bool = True,
):
    """
    Crop the snippets of speed traces that are aligned to different epochs

    Parameters
    ----------
    reward_sites : pd.DataFrame
        DataFrame containing the reward sites information (odor sites)
    continuous_data : pd.DataFrame
        DataFrame containing the continuous data (encoder, sniffing, etc)
    mouse : str
        Mouse name
    session : str
        Session name
    aligned : str
        Column name to align the snippets
    window : tuple
        Time window to crop the snippets
    taken_col: string
        name of the column that you want to segment the data from. Default is 'filtered_velocity'

    Returns
    -------
    trial_summary : pd.DataFrame
        DataFrame containing the snippets of speed traces aligned to different epochs

    """
    trial_list = []
    samples_per_second = 0.004
    
    # Iterate through reward sites and align the continuous data to whatever value was chosen. If aligned is used, it will align to any of the columns with time values.
    # If align is empty, it will align to the index, which in the case of the standard reward sites is the start of the odor site.
    for start_reward, row in reward_sites.iloc[:-1].iterrows():
        if cropped_to_length == 'sniff':
            # window[0] = -1
            # window[1] = row['odor_duration']
            window[0] = 0
            window[1] = row['next_index'] - start_reward   
        elif cropped_to_length == 'patch':    
            window[0] = row['time_since_entry']
            window[1] = row['exit_epoch']
        elif cropped_to_length == 'epoch':
            window[0] =  row['start_time'] - row[aligned]
            window[1] = row['duration_epoch']
        else:
            pass
            
        trial_average = pd.DataFrame()
        if aligned != 'index':
            trial = continuous_data[(continuous_data.index >= row[aligned] + window[0]) & (continuous_data.index < row[aligned] + window[1])][taken_col]
            trial.index -= row[aligned]
            time_reference = row[aligned]
        else:
            trial = continuous_data.loc[
                start_reward + window[0] : start_reward + window[1], taken_col
            ]

            trial.index -= start_reward
            time_reference = start_reward
            
        if continuous == True:
            # Assuming trial.values, window, and samples_per_second are defined
            # Calculate the maximum number of intervals that can fit within the available data points
            max_intervals = len(trial.values) * samples_per_second

            # Calculate the actual stop value based on the maximum possible intervals
            actual_stop = min(window[1], window[0] + max_intervals)

            # Generate the time range with the adjusted stop value
            times = np.arange(window[0], actual_stop, samples_per_second)
            if len(times) != len(trial.values):
                # print('Different timing than values, ', len(times), len(trial.values))
                trial = trial.values[:len(times)]
            else:
                trial = trial.values
            trial_average["times"] = times

        else:
            trial_average["times"] = trial.index     
            trial = trial.values    
             
        
        trial_average['time_reference'] = time_reference
        
        if len(trial) == len(trial_average["times"]):
            if "filtered_velocity" == taken_col:
                trial_average["speed"] = trial
            else:
                trial_average[taken_col] = trial
        else:
            print(f"Length mismatch for reward site at index {start_reward}: trial length {len(trial)} vs times length {len(trial_average['times'])}. Skipping this trial.")
            continue
            
        # Rewrites all the columns in the reward_sites to be able to segment the chosen traces in different values
        for column in reward_sites.columns:
            trial_average[column] = np.repeat(row[column], len(trial))
            
        trial_list.append(trial_average)

    if (len(trial_list) == 0):
        print('No trials collected, check the parameters of the function')
        return pd.DataFrame(columns=['times', 'time_reference', taken_col] + list(reward_sites.columns))
    else:
        trial_summary = pd.concat(trial_list, ignore_index=True)
        return trial_summary

def trial_collection_distance(
    reward_sites: pd.DataFrame,
    continuous_data: pd.DataFrame,
    aligned: str = 'index',
    cropped_to_length: str = 'window',
    window: list = [-0.5, 2],
    taken_col: str = "filtered_velocity",
    continuous: bool = True,
):
    """
    Crop the snippets of speed traces that are aligned to different epochs

    Parameters
    ----------
    reward_sites : pd.DataFrame
        DataFrame containing the reward sites information (odor sites)
    continuous_data : pd.DataFrame
        DataFrame containing the continuous data (encoder, sniffing, etc)
    mouse : str
        Mouse name
    session : str
        Session name
    aligned : str
        Column name to align the snippets
    window : tuple
        Time window to crop the snippets
    taken_col: string
        name of the column that you want to segment the data from. Default is 'filtered_velocity'

    Returns
    -------
    trial_summary : pd.DataFrame
        DataFrame containing the snippets of speed traces aligned to different epochs

    """
    trial_summary = pd.DataFrame()
    samples_per_second = np.around(np.mean(continuous_data.index.diff().dropna()), 3)
    
    # Iterate through reward sites and align the continuous data to whatever value was chosen. If aligned is used, it will align to any of the columns with time values.
    # If align is empty, it will align to the index, which in the case of the standard reward sites is the start of the odor site.
    for start_reward, row in reward_sites.iloc[:-1].iterrows():
        if cropped_to_length == 'sniff':
            # window[0] = -1
            # window[1] = row['odor_duration']
            window[0] = 0
            window[1] = row['next_index'] - start_reward   
        elif cropped_to_length == 'patch':    
            window[0] = row['time_since_entry']
            window[1] = row['exit_epoch']
        elif cropped_to_length == 'epoch':
            window[0] = -2
            window[1] = row['duration_epoch']
        else:
            pass
            
        trial_average = pd.DataFrame()
        if aligned != 'index':
            trial = continuous_data[(continuous_data['Position'] >= row[aligned] + window[0]) & (continuous_data['Position'] < row[aligned] + window[1])][taken_col]
            trial.index -= row[aligned]
            time_reference = row[aligned]
        else:
            trial = continuous_data.loc[
                start_reward + window[0] : start_reward + window[1], taken_col
            ]

            trial.index -= start_reward
            time_reference = start_reward
            
        if continuous == True:
            # Assuming trial.values, window, and samples_per_second are defined
            # Calculate the maximum number of intervals that can fit within the available data points
            max_intervals = len(trial.values) * samples_per_second

            # Calculate the actual stop value based on the maximum possible intervals
            actual_stop = min(window[1], window[0] + max_intervals)

            # Generate the time range with the adjusted stop value
            times = np.arange(window[0], actual_stop, samples_per_second)
            if len(times) != len(trial.values):
                # print('Different timing than values, ', len(times), len(trial.values))
                trial = trial.values[:len(times)]
            else:
                trial = trial.values
            trial_average["times"] = times
        elif continuous == 'distance':
            trial_average["times"] = trial['Position']
            trial = trial.values
        else:
            trial_average["times"] = trial.index     
            trial = trial.values    
             
        
        trial_average['time_reference'] = time_reference
        
        if len(trial) == len(trial_average["times"]):
            if "filtered_velocity" == taken_col:
                trial_average["filtered_velocity"] = trial
            else:
                trial_average[taken_col] = trial
        else:
            continue
            
        # Rewrites all the columns in the reward_sites to be able to segment the chosen traces in different values
        for column in reward_sites.columns:
            trial_average[column] = np.repeat(row[column], len(trial))
        
        trial_summary = pd.concat([trial_summary, trial_average], ignore_index=True)

    return trial_summary

def raster_with_velocity(
    active_site: pd.DataFrame,
    stream_data: pd.DataFrame,
    color_dict_label: dict = None,
    save = False,
    with_velocity: bool = True,
    with_licks: bool = True,
    with_odor_triggers: bool = True,
    barplots: bool = True,
    paper_style: bool = False,
    forced_reward_times=None,
    velocity_linewidth: float = 0.5,  # velocity trace width in paper style
    disengagement_patch: float = None,
):
    """
    paper_style: velocity is clipped to its 1-99 % range and drawn inside its own patch row (as in the
        aind-vr-foraging paper raster), and tone / reward use the paper's circle markers.
    forced_reward_times: 1-D array of ForceGiveReward times (s, same clock as patch_onset); drawn as stars in the patch row they fall in.
    disengagement_patch: patch-number position (e.g. last engaged patch + 0.5) of a dashed horizontal line for the inferred disengagement.
    """
            
    _color_pool = cycle([color1, color2, color3, color4, color5, color6, color7, color8, color9])    
    if color_dict_label is None:
        # Build color_dict_label dynamically from the actual labels in your data
        unique_labels = active_site["patch_label"].unique()
        color_dict_label = {label: next(_color_pool) for label in unique_labels}

    test_df = active_site.groupby('patch_number').agg({'time_since_entry': 'min', 'patch_onset': 'mean','exit_epoch' : 'max'})
    test_df.reset_index(inplace=True)
    test_df.fillna(15, inplace=True)   
    
    if len(test_df) <= 1:
        print('Not enough patches to plot raster with velocity')
        return
    
    if with_velocity:
        trial_summary = trial_collection(test_df, stream_data.encoder_data, aligned='patch_onset', cropped_to_length='patch')
        if len(trial_summary) == 0 or trial_summary['speed'].dropna().empty:
            print('No velocity data available for this session')
            return
    
    if with_licks:
        lick_summary = trial_collection(test_df, stream_data.lick_onset, aligned='patch_onset', cropped_to_length='patch', taken_col='Channel0', continuous=False)
        if len(lick_summary) == 0:
            print('No lick data available for this session')
            with_licks = False

    if with_odor_triggers:
        odor_summary = trial_collection(test_df, stream_data.odor_triggers, aligned='patch_onset', cropped_to_length='patch', taken_col='odor', continuous=False)
        if len(odor_summary) == 0:
            print('No odor triggers')
            with_odor_triggers = False
        
    n_patches = active_site.patch_number.nunique()
    n_max_stops = active_site.site_number.max() + 1
    fig, ax1 = plt.subplots(figsize=(15+ n_max_stops/2, n_patches/2))
    if not paper_style:
        ax2 = ax1.twinx()

    velocity_clean = trial_summary['speed'].dropna()
    max_speed = np.quantile(velocity_clean, 0.99)
    min_speed = np.quantile(velocity_clean, 0.01)  # can be negative (paper style)
    
    print('Max speed for y-axis limit:', max_speed)

    if paper_style:
        tone_kw = dict(color='#d42327', marker='o', edgecolor='none', s=n_patches*0.2, alpha=1)
        reward_kw = dict(color='#b3cde4', marker='o', edgecolor='#0e4b81', linewidth=0.4, s=n_patches*0.2, alpha=1)
    else:
        tone_kw = dict(color='red', marker='s', s=n_patches*0.2, edgecolor='black', linewidth=0.5, alpha=0.9)
        reward_kw = dict(color='blue', marker='o', s=n_patches*0.2, edgecolor='black', linewidth=0.5, alpha=0.9)
    tone_kw = {"zorder": 5, "label": "Tone", **tone_kw}
    reward_kw = {"zorder": 5, "label": "Reward", **reward_kw}

    # Patch label markers (paper style): color = patch type (all the delayed patches share one color, same for single / null),
    # shape = variant of the patch label (set1, set2, ...); every label gets its own legend entry
    # patches named by reward probability keep a fixed pairing: odor_90 -> color1, odor_60 -> color2, odor_0 -> color3
    patch_type_colors = {'delayed': '#1b9e77', 'single': '#d95f02', 'null': '#7570b3', 'double': '#e7298a',
                         'odor_90': color1, 'odor_60': color2, 'odor_0': color3}
    variant_markers = ['s', '^', 'D', 'o', 'v', 'P', 'X', 'h']
    def patch_marker_style(label):
        label = str(label)
        if 'delayed' in label:
            patch_type = 'delayed'
        elif 'single' in label:
            patch_type = 'single'
        elif 'no_reward' in label or 'noreward' in label or 'null' in label:
            patch_type = 'null'
        elif 'double' in label:
            patch_type = 'double'
        else:
            patch_type = label  # unknown patch types keep their own color
        if patch_type not in patch_type_colors:
            patch_type_colors[patch_type] = next(_color_pool)
        variant = re.search(r'(\d+)$', label.split('set')[-1]) if 'set' in label else None
        variant = int(variant.group(1)) - 1 if variant else 0
        return patch_type_colors[patch_type], variant_markers[variant % len(variant_markers)]

    # Forced rewards: one star per ForceGiveReward, in the row of the patch it happened in (time relative to patch onset)
    if forced_reward_times is not None and len(forced_reward_times) > 0:
        forced_reward_times = np.sort(np.asarray(forced_reward_times, dtype=float))
        for _, prow in test_df.iterrows():
            ref = float(prow['patch_onset'])
            lo = np.searchsorted(forced_reward_times, ref + float(prow['time_since_entry']), side='left')
            hi = np.searchsorted(forced_reward_times, ref + float(prow['exit_epoch']), side='right')
            if hi > lo:
                rel = forced_reward_times[lo:hi] - ref
                ax1.scatter(rel, np.full(len(rel), prow['patch_number']), color='gold', marker='*', s=n_patches*5,
                            edgecolor='black', linewidth=0.5, zorder=7, label='Forced reward')
    for index, row in active_site.iterrows():
        if row['label'] == 'InterPatch':
            color = '#b3b3b3'
        elif row['label'] == 'InterSite':
            color = '#808080'
        elif row['label'] == 'PostPatch':
            color = '#b3b3b3'
            
        if row['label'] == 'OdorSite':
            if row['site_number'] == 0:
                if paper_style:
                    patch_color, patch_marker = patch_marker_style(row.patch_label)
                    ax1.scatter(0, row.patch_number, color=patch_color, marker=patch_marker, s=60, edgecolor='black', linewidth=0.3,
                                zorder=6, label=str(row.patch_label))
                else:
                    ax1.scatter(0, row.patch_number, color=color_dict_label[row.patch_label], marker='s', s=60, edgecolor='black', linewidth=0.0)
            if row["is_reward"] == 1 and row["is_choice"] == True:
                color = "steelblue"
                ax1.scatter(row.choice_cue_time - row.patch_onset, row.patch_number, **tone_kw)
                ax1.scatter(row.reward_onset_time - row.patch_onset, row.patch_number, **reward_kw)
            elif row["is_reward"] == 0 and row["is_choice"] == True:
                color = "pink"
                ax1.scatter(row.choice_cue_time - row.patch_onset, row.patch_number, **tone_kw)
            else:
                color = 'yellow'
                
        if barplots:
            ax1.barh(int(row['patch_number']), left=row.time_since_entry, height=0.85,
                    width=row.duration_epoch, color=color, linewidth=0.5, alpha=0.8)
        
        if with_velocity:
            if row['time_since_entry'] < 0:
                current_trial = trial_summary[trial_summary['patch_number'] == row['patch_number']]
                if paper_style:
                    # clipped to its 1-99 % range and kept inside the patch row (bottom of the row = min speed)
                    vel = current_trial['speed'].clip(lower=min_speed, upper=max_speed)
                    ax1.plot(current_trial['times'], row['patch_number'] - 0.5 + (vel - min_speed) / (max_speed - min_speed),
                            color='black', alpha=0.8, zorder=3, linewidth=velocity_linewidth)
                else:
                    ax2.plot(current_trial['times'], current_trial['speed'] + (max_speed * (row['patch_number'])) + max_speed / 1.8,
                            color='black', linewidth=0.8, alpha=0.8)
                    ax2.set_ylim(0, max_speed * (active_site['patch_number'].max() + 2))
                
        if with_licks:
            if row['time_since_entry'] < 0:
                current_trial = lick_summary[lick_summary['patch_number'] == row['patch_number']]
                ax1.scatter(current_trial['times'], current_trial['patch_number'],
                        color='black', linewidth=0.8, alpha=0.8, marker='|', s = n_patches*0.5)

        if with_odor_triggers:
            if row['time_since_entry'] < 0:
                current_trial = odor_summary[odor_summary['patch_number'] == row['patch_number']]
                onset_trials = current_trial[current_trial['odor'] == 1]
                offset_trials = current_trial[current_trial['odor'] == 0]
                ax1.scatter(onset_trials['times'], onset_trials['patch_number'],
                        color='orange', linewidth=2, alpha=1, marker='|', s = n_patches*1, zorder=10, label='Odor on')
                ax1.scatter(offset_trials['times'], offset_trials['patch_number'],
                        color='purple', linewidth=2, alpha=1, marker='|', s = n_patches*1, zorder=10, label='Odor off')
                
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("Patch number")
    sns.despine()
    ax1.set_ylim(-1, max(active_site.patch_number) + 1)
    if disengagement_patch is not None:
        ax1.axhline(disengagement_patch, color='black', linestyle='--', linewidth=1.2, zorder=8)
        ax1.text(0.005, disengagement_patch, ' inferred disengagement', transform=ax1.get_yaxis_transform(),
                 ha='left', va='bottom', fontsize=9)
    
    if active_site.groupby('patch_number').time_since_entry.min().min() < -50:
        time_left = -50
    else:
        time_left = active_site.groupby('patch_number').time_since_entry.min().min()
    
    if active_site.groupby('patch_number').time_since_entry.max().max() > 300:
        time_right = 250
    else:
        time_right = active_site.groupby('patch_number').time_since_entry.max().max()
      
    ax1.set_xlim(time_left, time_right)
    ax1.yaxis.set_major_locator(plt.MultipleLocator(5))
    ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: int(x) if x == int(x) else ''))
    
    # Create legend
    handles, labels = ax1.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    ax1.legend(by_label.values(), by_label.keys(), loc='upper right')
    
    if save:
        save.savefig(fig)
        plt.close(fig)
    else:
        plt.show()
        plt.close(fig)

def pstay_past_no_rewards(reward_sites, config, save=False, summary: bool = False):
    odor_label_list = reward_sites["odor_label"].unique()
    df_results_summary = pd.DataFrame()

    fig, ax1 = plt.subplots(
        1, len(odor_label_list), figsize=(4 * len(odor_label_list), 4)
    )
    for i, odor_label in enumerate(odor_label_list):
        if len(odor_label_list) != 1:
            ax = ax1[i]
        else:
            ax = ax1

        df_results = (
            reward_sites.loc[reward_sites["odor_label"] == odor_label]
            .groupby("past_no_reward_count")["site_number"]
            .count()
            .reset_index()
        )
        df_results["p(Stay)"] = (
            reward_sites.loc[reward_sites["odor_label"] == odor_label]
            .groupby("past_no_reward_count")["is_choice"]
            .mean()
        )
        df_results = df_results.loc[df_results["site_number"] >= 3]

        sufficient_sites = df_results.site_number.unique()

        df_results["odor_label"] = odor_label
        df_results["amount"] = reward_sites.loc[
            reward_sites["odor_label"] == odor_label
        ]["amount"].unique()[0]
        df_results_summary = pd.concat([df_results, df_results_summary])

        ax.set_title(
            odor_label
            + "_"
            + reward_sites.loc[reward_sites["odor_label"] == odor_label][
                "is_reward"
            ]
            .max()
            .astype(str)
        )
        sns.lineplot(
            x="past_no_reward_count",
            y="p(Stay)",
            data=df_results,
            color="k",
            marker="o",
            ax=ax,
        )
        ax.set_xlabel("Previous unrewarded")
        ax.set_ylabel("P(Stay)")
        ax.set_ylim([-0.05, 1.05])
        ax.set_title(
            odor_label
            + "_"
            + reward_sites.loc[reward_sites["odor_label"] == odor_label][
                "is_reward"
            ]
            .max()
            .astype(str)
        )

        # ax[i].xaxis.set_major_formatter(FuncFormatter(format_func))
        # ax[i].xaxis.set_major_locator(FixedLocator(sufficient_sites))

        for j in range(len(df_results)):
            if df_results["p(Stay)"].values[j] < 0.1:
                ax.text(
                    df_results["past_no_reward_count"].values[j],
                    df_results["p(Stay)"].values[j] + 0.1,
                    str(df_results["site_number"].values[j]),
                    ha="center",
                    size=10,
                    color="red",
                )
            else:
                ax.text(
                    df_results["past_no_reward_count"].values[j],
                    df_results["p(Stay)"].values[j] - 0.1,
                    str(df_results["site_number"].values[j]),
                    ha="center",
                    size=10,
                    color="red",
                )

        ax.set_xticks(df_results["past_no_reward_count"].values)

    sns.despine()
    plt.tight_layout()
    if save != False:
        save.savefig(fig)
    else:
        plt.show()
    plt.close(fig)

    if summary == True:
        return df_results_summary


def pstay_site_number(reward_sites, config, save=False, summary: bool = False):
    odor_label_list = reward_sites["odor_label"].unique()
    df_results_summary = pd.DataFrame()

    fig, ax1 = plt.subplots(
        1, len(odor_label_list), figsize=(4 * len(odor_label_list), 4)
    )
    for i, odor_label in enumerate(odor_label_list):
        if len(odor_label_list) != 1:
            ax = ax1[i]
        else:
            ax = ax1

        df_results = (
            reward_sites.loc[reward_sites["odor_label"] == odor_label]
            .groupby("site_number")["label"]
            .count()
            .reset_index()
        )
        df_results.rename(columns={"label": "total_trials"}, inplace=True)
        df_results["p(Stay)"] = (
            reward_sites.loc[reward_sites["odor_label"] == odor_label]
            .groupby("site_number")["is_choice"]
            .mean()
        )
        df_results = df_results.loc[df_results["total_trials"] >= 3]
        sufficient_sites = df_results.site_number.unique()

        df_results["odor_label"] = odor_label
        df_results["amount"] = reward_sites.loc[
            reward_sites["odor_label"] == odor_label
        ]["amount"].unique()[0]
        df_results_summary = pd.concat([df_results, df_results_summary])

        ax.set_title(
            odor_label
            + "_"
            + reward_sites.loc[reward_sites["odor_label"] == odor_label][
                "is_reward"
            ]
            .max()
            .astype(str)
        )
        sns.lineplot(
            x="site_number", y="p(Stay)", data=df_results, color="k", marker="o", ax=ax
        )
        ax.set_xlabel("Visit number")
        ax.set_ylabel("P(Stay)")
        ax.set_ylim([-0.05, 1.05])

        for j in range(len(df_results)):
            if df_results["p(Stay)"].values[j] < 0.1:
                ax.text(
                    df_results["site_number"].values[j],
                    df_results["p(Stay)"].values[j] + 0.1,
                    str(df_results["total_trials"].values[j]),
                    ha="center",
                    size=10,
                    color="red",
                )
            else:
                ax.text(
                    df_results["site_number"].values[j],
                    df_results["p(Stay)"].values[j] - 0.1,
                    str(df_results["total_trials"].values[j]),
                    ha="center",
                    size=10,
                    color="red",
                )

        ax.xaxis.set_major_formatter(FuncFormatter(format_func))
        ax.xaxis.set_major_locator(FixedLocator(sufficient_sites))
        ax.set_ylim(0, 1)

    sns.despine(trim=True, offset=4)
    plt.tight_layout()
    if save != False:
        save.savefig(fig)
    else:
        plt.show()
    plt.close(fig)

    if summary == True:
        return df_results_summary


def length_distributions(
    active_site: pd.DataFrame, data, delay: bool = False, save=False, max_delay: float = 2.0, fig=None
):
    """Histograms of the gap, inter-patch and (optionally) reward delay.
    Each reward (GiveReward) is paired with the closest earlier choice (ChoiceFeedback); rewards without an earlier choice
    (e.g. given by hand) or with a delay outside [0, max_delay] s are left out, and the number left out is written in the title."""

    def histogram(ax, values, title, xlabel, **kwargs):
        values = np.asarray(values, dtype=float)
        values = values[np.isfinite(values)]
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        if len(values) == 0:
            ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
            return
        counts = ax.hist(values, bins=20, color="black", **kwargs)[0]
        ax.vlines(np.median(values), 0, max(counts), color="red", linewidth=2)

    own_fig = fig is None  # fig: figure or subfigure to draw in (several plots in one page)
    if own_fig:
        fig, ax = plt.subplots(1, 3, figsize=(12, 4))
    else:
        ax = fig.subplots(1, 3)
    if "Gap" in active_site["label"].values:
        gap_size = active_site.loc[active_site["label"] == "Gap"].length.values
    else:
        gap_size = active_site.loc[active_site["label"] == "InterSite"].length.values
    histogram(ax[0], gap_size, "Gap", "Distance (mm)")

    intersite_size = active_site.loc[active_site["label"] == "InterPatch"].length.values
    histogram(ax[1], intersite_size, "InterPatch", "Distance (mm)")

    if delay == True:
        streams = data["software_events"].streams
        choice_times = np.sort(streams.ChoiceFeedback.data.index.values.astype(float))
        reward_times = np.sort(streams.GiveReward.data.index.values.astype(float))
        delays = np.full(len(reward_times), np.nan)
        if len(choice_times):
            previous = np.searchsorted(choice_times, reward_times, side="right") - 1
            has_choice = previous >= 0
            delays[has_choice] = reward_times[has_choice] - choice_times[previous[has_choice]]
        valid = (delays >= 0) & (delays <= max_delay)
        n_left_out = int(len(delays) - valid.sum())
        title = "Delay" if n_left_out == 0 else f"Delay ({n_left_out} of {len(delays)} left out)"
        histogram(ax[2], delays[valid], title, "Time (s)", range=(0, max_delay))

    sns.despine(fig=fig)
    if not own_fig:
        return

    if save != False:
        save.savefig(fig)
        plt.close(fig)
    else:
        plt.show()


def raster_plot(x_start, pdf):
    fig, axs = plt.subplots(1, 1, figsize=(20, 4))

    _legend = {}
    for idx, site in enumerate(sites.iloc[:-1].iterrows()):
        site_label = site[1]["data"]["label"]
        if site_label == "Reward":
            site_label = f"Odor {site[1]['data']['odor']['index']+1}"
            facecolor = label_dict[site_label]
        elif site_label == "OdorSite":
            site_label = f"Odor {site[1]['data']['odor_specification']['index']+1}"
            facecolor = label_dict[site_label]
        elif site_label == "InterPatch":
            facecolor = label_dict[site_label]
        else:
            site_label = "InterSite"
            facecolor = label_dict["InterSite"]

        p = Rectangle(
            (sites.index[idx] - zero_index, -2),
            sites.index[idx + 1] - sites.index[idx],
            8,
            linewidth=0,
            facecolor=facecolor,
            alpha=0.5,
        )
        _legend[site_label] = p
        axs.add_patch(p)

    s, lw = 400, 2
    # Plotting raster
    y_idx = -0.4
    _legend["Choice Tone"] = axs.scatter(
        choice_feedback.index - zero_index + 0.2,
        choice_feedback.index * 0 + y_idx,
        marker="s",
        s=100,
        lw=lw,
        c="darkblue",
        label="Choice Tone",
    )
    y_idx += 1
    _legend["Lick"] = axs.scatter(
        lick_onset.index - zero_index,
        lick_onset.index * 0 + y_idx,
        marker="|",
        s=s,
        lw=lw,
        c="k",
        label="Lick",
    )
    _legend["Reward"] = axs.scatter(
        give_reward.index - zero_index,
        give_reward.index * 0 + y_idx,
        marker=".",
        s=s,
        lw=lw,
        c="deepskyblue",
        label="Reward",
    )
    _legend["Waits"] = axs.scatter(
        succesfullwait.index - zero_index,
        succesfullwait.index * 0 + 1.2,
        marker=".",
        s=s,
        lw=lw,
        c="green",
        label="Reward",
    )

    # _legend["Odor_on"] = axs.scatter(odor_on - zero_index,
    #     odor_on*0 + 2.5,
    #     marker="|", s=s, lw=lw, c='pink',
    #     label="ON")

    # _legend["Odor_off"] = axs.scatter(odor_off - zero_index,
    #     odor_off*0 + 2.5,
    #     marker="|", s=s, lw=lw, c='purple',
    #     label="ON")

    y_idx += 1

    # ax.set_xticks(np.arange(0, sites.index[-1] - zero_index, 10))
    axs.set_yticklabels([])
    axs.set_xlabel("Time(s)")
    axs.set_ylim(bottom=-1, top=3)
    axs.grid(False)
    plt.gca().yaxis.set_visible(False)

    ax2 = axs.twinx()
    _legend["Velocity"] = ax2.plot(
        encoder_data.index - zero_index,
        encoder_data.filtered_velocity,
        c="k",
        label="Encoder",
        alpha=0.8,
    )[0]
    try:
        v_thr = config.streams.TaskLogic.data["operationControl"]["positionControl"][
            "stopResponseConfig"
        ]["velocityThreshold"]
    except:
        v_thr = 8
    _legend["Stop Threshold"] = ax2.plot(
        ax2.get_xlim(), (v_thr, v_thr), c="k", label="Encoder", alpha=0.5, lw=2, ls="--"
    )[0]
    ax2.grid(False)
    ax2.set_ylim((-5, 70))
    ax2.set_ylabel("Velocity (cm/s)")

    axs.legend(
        _legend.values(),
        _legend.keys(),
        bbox_to_anchor=(1.05, 0.5),
        loc="center left",
        borderaxespad=0.0,
    )
    axs.set_xlabel("Time(s)")
    axs.grid(False)
    axs.set_ylim(bottom=-1, top=4)
    axs.set_yticks([0, 3])
    axs.yaxis.tick_right()
    axs.set_xlim([x_start, x_start + 80])
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)

def update_values(reward_sites, save = False, fig=None):
    own_fig = fig is None  # fig: figure or subfigure to draw in (several plots in one page)
    if own_fig:
        fig, ax = plt.subplots(3,1, figsize=(10,10), sharex=True)
    else:
        ax = fig.subplots(3, 1, sharex=True)
    try:
        sns.lineplot(data=reward_sites, x='odor_sites', y='velocity_threshold_cms', color='black', ax=ax[0])
        ax[0].set_ylabel('Velocity \n threshold (cm/s)')
    except:
        pass
    
    try:
        sns.lineplot(data=reward_sites, x='odor_sites', y='delay_s', color='black', ax=ax[1])
        ax[1].set_ylabel('Delay (s)')
    except:
        pass
    
    try:
        sns.lineplot(data=reward_sites, x='odor_sites', y='stop_duration_s', color='black', ax=ax[2])
        ax[2].set_ylabel('Stop duration (s)')
        ax[2].set_xlabel('Odor sites')
    except:
        pass
    
    sns.despine(fig=fig)
    if not own_fig:
        return
    plt.tight_layout()
    
    if save:
        save.savefig(fig)
    else:
        plt.show()
    plt.close(fig)