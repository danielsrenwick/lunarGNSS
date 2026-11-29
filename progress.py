"""Draws the progress of a run of main.py as a PNG file.

Usage (from the repository folder):
  uv run --group plot python progress.py GENERATIONS_DIR
                                         [--output FILE.png] [--watch SECONDS]

It reads <GENERATIONS_DIR>/progress.jsonl (one line for each generation,
see main._report_progress). A line of an older main.py has only the
session, the generation, hv, gain, n_feasible and reason. For such lines
the outcome counts are made again from <GENERATIONS_DIR>/evaluations.jsonl
(one line for each design), with the buckets of evaluation.outcome_bucket.
The other new values (best objectives, times) are then not shown.

A folder can have the lines of several sessions (each --resume starts a
new session). For each generation the LAST line in the file is used: it is
the latest session. A resume from an earlier generation file starts a new
branch: the lines of the older sessions after that generation are then
not used. A vertical grey line marks the first generation of each later
session (a resume).

The four panels:
  (a) the hypervolume, and below it the gain over the window (percent)
      with the line of hv_tol. The run can stop when the gain is below the
      line, from min_generations (dotted line)
  (b) the feasible designs: kept by CTAEA (pop and da), feasible of the
      designs evaluated in the generation, and the new non-dominated
      designs
  (c) the best feasible value of each objective, divided by its limit
      (the upper end of the hypervolume box), so 1 is at the limit
  (d) the outcomes of the evaluated designs of each generation, and below
      them the wall time of each generation
  (e) the front in all four objectives: the feasible designs that no
      other feasible design dominates, with GDOP, HDOP and dV on the three
      axes and the number of satellites as the colour. It is made from
      <GENERATIONS_DIR>/evaluations.jsonl with the constraints of
      <GENERATIONS_DIR>/settings.yaml (see load_front). The hypervolume of
      panel (a) is the volume that the designs kept by CTAEA dominate, so
      it is the volume of this front or a little less

The PNG file is 3840 x 2160 pixels (4K UHD, see FIGURE_INCHES and DPI).
It is written to a temporary file first and then replaces the
old file, so a viewer never reads half a file. --watch draws it again every
SECONDS seconds until Ctrl+C.

This script needs matplotlib (the dependency group "plot"). main.py and the
worker processes do not import it.
"""
import argparse
import json
import os
import sys
import tempfile
import time

import numpy as np

import evaluation

PROGRESS_FILE = "progress.jsonl"
EVALUATIONS_FILE = "evaluations.jsonl"
SETTINGS_FILE = "settings.yaml"
OBJECTIVES = (("gdop", "GDOP", ""), ("hdop", "HDOP", ""),
              ("dv", "dV", " km/s/yr"), ("t", "T", " satellites"))

# a small fixed palette that people with colour blindness can tell apart
# (checked for each pair of neighbours). Each line also has its own marker
PALETTE = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4")
INK = "#2b2b2b"
MUTED = "#6b6b6b"
GRID = "#e4e4e2"
SURFACE = "#ffffff"

# the size of the PNG file: 4K UHD, 3840 x 2160 pixels (16:9). The figure
# is 16 x 9 inches at 240 dots per inch, so the text has the same size
# relative to the image as on a 16 inch wide figure
FIGURE_INCHES = (16.0, 9.0)
DPI = 240
MARKERS = ("o", "s", "^", "D")


# the JSON objects of a JSON Lines file. A line that is not complete JSON
# (for example a line that main.py writes now) is skipped. No file: []
def read_jsonl(path):
    lines = []
    if not os.path.exists(path):
        return lines
    with open(path, encoding="utf-8") as handle:
        for text in handle:
            text = text.strip()
            if not text:
                continue
            try:
                value = json.loads(text)
            except ValueError:
                continue
            if isinstance(value, dict):
                lines.append(value)
    return lines


# the outcome counts of each generation from the lines of
# evaluations.jsonl: {generation: {"outcomes": {...}, "n_evaluated": n,
# "escaped_satellites": n}}. For each generation only the lines of its
# last session are used (a generation evaluated again after --resume). A
# line without a generation (a run from before the generation numbers) is
# not used
def outcomes_from_evaluations(lines):
    latest = {}
    for line in lines:
        generation = line.get("generation")
        if generation is None:
            continue
        latest[generation] = line.get("session")
    counted = {}
    for line in lines:
        generation = line.get("generation")
        if generation is None or line.get("session") != latest[generation]:
            continue
        entry = counted.setdefault(generation, {
            "outcomes": dict.fromkeys(evaluation.BUCKETS, 0),
            "n_evaluated": 0, "escaped_satellites": 0})
        try:
            bucket = evaluation.outcome_bucket(line.get("outcome"),
                                               line.get("reason"),
                                               line.get("n_nan_dv"))
        except (KeyError, ValueError):
            continue
        entry["outcomes"][bucket] += 1
        entry["n_evaluated"] += 1
        entry["escaped_satellites"] += int(line.get("n_nan_dv") or 0)
    return counted


# the limits of the objectives from <folder>/settings.yaml (for lines
# without "limits"), as in main.hypervolume_box: max_gdop, max_hdop,
# max_dv_per_year and max_satellites (or s * p of the upper bounds if
# null). None if the file is missing or has no constraints
def limits_from_settings(folder):
    path = os.path.join(folder, SETTINGS_FILE)
    if not os.path.exists(path):
        return None
    try:
        import yaml
        with open(path, encoding="utf-8") as handle:
            values = yaml.safe_load(handle) or {}
        limits = values["constraints"]
        satellites = limits.get("max_satellites")
        if satellites is None:
            bounds = values["optimiser"]["bounds"]
            satellites = bounds["s"][1] * bounds["p"][1]
        return {"gdop": float(limits["max_gdop"]),
                "hdop": float(limits["max_hdop"]),
                "dv": float(limits["max_dv_per_year"]),
                "t": float(satellites)}
    except (ImportError, KeyError, TypeError, ValueError, OSError):
        return None


# the position on the generation axis of a resume: the first line of a
# new session (line) comes after the line `previous` of the file. A
# resumed run continues with the next generation, so the mark is just
# before it (generation - 0.5). A resumed run that has already stopped
# writes the line of the loaded generation again, with its reason: then
# the mark is just after it (generation + 0.5)
def resume_position(line, previous):
    generation = line["generation"]
    if (previous is not None and previous.get("generation") == generation
            and line.get("reason")):
        return generation + 0.5
    return generation - 0.5


# the line to use for a generation that has the line `earlier` (or None)
# and then `line`. The later line wins. But a resumed run that has already
# stopped writes the line of the loaded generation again without an
# evaluated design (n_evaluated 0): its values that are null (outcomes,
# times) then come from the earlier line
def merge_line(earlier, line):
    if earlier is None or line.get("n_evaluated") != 0:
        return line
    merged = dict(earlier)
    merged.update({key: value for key, value in line.items()
                   if value is not None and key != "n_evaluated"})
    return merged


# the progress of the run in folder, as a dict:
#   records   one line of progress.jsonl for each generation (the last
#             line of that generation), in the order of the generations.
#             When a later session starts at generation g, the lines of
#             the older sessions after g are dropped (another branch)
#   resumes   the position of each resume on the generation axis (see
#             resume_position)
#   limits    the limits of the objectives ({gdop, hdop, dv, t}) or None
#   folder    the folder
# The records that have no "outcomes" get them from evaluations.jsonl if
# it has that generation (with "rebuilt": True)
def load_progress(folder):
    lines = read_jsonl(os.path.join(folder, PROGRESS_FILE))
    byGeneration = {}
    sessions = []
    resumes = set()
    previous = None
    for line in lines:
        generation = line.get("generation")
        if generation is None:
            continue
        session = line.get("session")
        if session not in sessions:
            sessions.append(session)
            if len(sessions) > 1:
                resumes.add(resume_position(line, previous))
                # a resume from an earlier generation file starts a new
                # branch of the run: the lines of the later generations
                # of the older sessions are not part of it
                for later in [g for g in byGeneration if g > generation]:
                    del byGeneration[later]
                resumes = {p for p in resumes if p <= generation + 0.5}
        byGeneration[generation] = merge_line(byGeneration.get(generation),
                                              line)
        previous = line
    resumes = sorted(resumes)
    records = [dict(byGeneration[g]) for g in sorted(byGeneration)]

    if any(record.get("outcomes") is None for record in records):
        rebuilt = outcomes_from_evaluations(
            read_jsonl(os.path.join(folder, EVALUATIONS_FILE)))
        for record in records:
            if (record.get("outcomes") is None
                    and record["generation"] in rebuilt):
                record.update(rebuilt[record["generation"]])
                record["rebuilt"] = True

    limits = None
    for record in reversed(records):
        if record.get("limits"):
            limits = record["limits"]
            break
    if limits is None:
        limits = limits_from_settings(folder)
    return {"records": records, "resumes": resumes, "limits": limits,
            "folder": folder}


# a number of a JSON line: null (NaN in the file) gives NaN
def _number(value):
    return float("nan") if value is None else float(value)


# the covered statistics of a JSON line (evaluation.record), or NO_STATS
def _stats(value):
    if not isinstance(value, dict):
        return evaluation.NO_STATS
    return evaluation.CoveredStats(**{
        name: _number(value.get(name))
        for name in ("mean", "std", "mean_3std", "p99", "max")})


# the evaluation.EvalResult of a line of evaluations.jsonl, with the
# values that evaluation.encode uses; None for a line that cannot be read
def result_from_line(line):
    try:
        return evaluation.EvalResult(
            evaluation.Outcome[line["outcome"]], line.get("reason") or "",
            int(line["t"]),
            gdop_3sigma=_number(line.get("gdop_3sigma")),
            hdop_3sigma=_number(line.get("hdop_3sigma")),
            mean_dv=_number(line.get("mean_dv")),
            gap_fraction=_number(line.get("gap_fraction")),
            gdop=_stats(line.get("gdop")), hdop=_stats(line.get("hdop")))
    except (KeyError, TypeError, ValueError):
        return None


# a mask of the rows of F (N, 4) that no other row dominates (all values
# smaller or equal, and one smaller). The rows must be unique. A row that
# is dominated is not used to remove others: each row that it dominates is
# also dominated by a row that is kept
def non_dominated(F):
    F = np.asarray(F, dtype=float)
    keep = np.ones(len(F), dtype=bool)
    for k in range(len(F)):
        if not keep[k]:
            continue
        dominated = (np.all(F[k] <= F, axis=1)
                     & np.any(F[k] < F, axis=1))
        keep &= ~dominated
    return keep


# the front of the run in folder: the feasible designs of all the
# generations in `records` (the lines of load_progress) that no other
# feasible design dominates. The objectives and the constraints come from
# evaluation.encode with the constraints of <folder>/settings.yaml, so
# they are those of the optimiser. For each generation only the designs of
# its last session in evaluations.jsonl are used (as in
# outcomes_from_evaluations). Returns {"F": (N, 4) array of [GDOP, HDOP,
# dV, T] of the front, "n_feasible": number of unique feasible designs},
# or None if the settings or the evaluations cannot be read. CTAEA keeps
# only some of these designs (pop and da), so the hypervolume of panel (a)
# can be a little smaller than the volume of this front
def load_front(folder, records):
    path = os.path.join(folder, SETTINGS_FILE)
    lines = read_jsonl(os.path.join(folder, EVALUATIONS_FILE))
    if not os.path.exists(path) or not lines:
        return None
    try:
        import config
        limits = config.read_settings(path).constraints
    except Exception:  # an old or damaged settings file: no front
        return None
    generations = {record["generation"] for record in records}
    latest = {}
    for line in lines:
        if line.get("generation") in generations:
            latest[line["generation"]] = line.get("session")
    results, X = [], []
    for line in lines:
        generation = line.get("generation")
        if (generation not in latest
                or line.get("session") != latest[generation]):
            continue
        result = result_from_line(line)
        if result is None or result.outcome == evaluation.Outcome.BUG:
            continue
        results.append(result)
        X.append(line.get("x"))
    if not results:
        return {"F": np.zeros((0, 4)), "n_feasible": 0}
    F, G = evaluation.encode(results, np.asarray(X, dtype=float), limits)
    feasible = np.all(G <= 0.0, axis=1) & np.all(np.isfinite(F), axis=1)
    F = np.unique(F[feasible], axis=0)
    return {"F": F[non_dominated(F)], "n_feasible": len(F)}


# a short text of the state of the run for the title
def state_text(record):
    if record.get("reason"):
        return "stopped: %s" % record["reason"]
    parts = []
    state = record.get("stop_state") or {}
    if record.get("min_generations") is not None:
        parts.append("min %d %s" % (record["min_generations"],
                                    "met" if state.get("min_generations")
                                    else "not met"))
    gain, tol = record.get("gain"), record.get("hv_tol")
    if gain is not None and tol is not None:
        parts.append("gain %.2g %% %s hv_tol %g %%" % (
            100.0 * gain, "<" if gain < tol else ">=", 100.0 * tol))
    elif tol is not None:
        parts.append("window not full")
    if record.get("max_generations") is not None:
        parts.append("cap %d / %d" % (record["generation"],
                                      record["max_generations"]))
    return "running" + (": " + ", ".join(parts) if parts else "")


def _values(records, key, scale=1.0):
    values = []
    for record in records:
        value = record.get(key)
        values.append(float("nan") if value is None else value * scale)
    return values


def _style(axis, ylabel):
    axis.set_ylabel(ylabel, color=INK)
    axis.tick_params(colors=MUTED, labelcolor=INK, labelsize=8)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axis.spines[side].set_color(MUTED)
    axis.grid(axis="y", color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)


def _mark_resumes(axis, resumes, label=False):
    for k, position in enumerate(resumes):
        axis.axvline(position, color=MUTED, linewidth=1.0,
                     linestyle=(0, (4, 3)),
                     label="resume" if label and k == 0 else None)


def _note(axis, text):
    axis.text(0.5, 0.78, text, transform=axis.transAxes, ha="center",
              va="center", color=MUTED, fontsize=8,
              bbox={"facecolor": SURFACE, "edgecolor": "none", "pad": 2})


# a legend on a white box without a border, so lines behind it do not
# cross its text
def _legend(axis, **options):
    options.setdefault("fontsize", 8)
    axis.legend(frameon=True, facecolor=SURFACE, edgecolor="none",
                framealpha=0.92, **options)


# draws the figure of the progress (see load_progress) and returns it (a
# matplotlib Figure, with the Agg backend)
def draw(progress):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    records = progress["records"]
    resumes = progress["resumes"]
    gens = [r["generation"] for r in records]
    last = records[-1]

    fig = Figure(figsize=FIGURE_INCHES, facecolor=SURFACE,
                 layout="constrained")
    # columns: (a) over (c), (b) over (d), and (e) over both rows
    outer = fig.add_gridspec(2, 3, width_ratios=(1.0, 1.0, 1.1))
    left = outer[0, 0].subgridspec(2, 1, height_ratios=(2.2, 1.0))
    right = outer[1, 1].subgridspec(2, 1, height_ratios=(2.2, 1.0))
    axHv = fig.add_subplot(left[0])
    axGain = fig.add_subplot(left[1], sharex=axHv)
    axFeas = fig.add_subplot(outer[0, 1], sharex=axHv)
    axBest = fig.add_subplot(outer[1, 0], sharex=axHv)
    axOut = fig.add_subplot(right[0], sharex=axHv)
    axTime = fig.add_subplot(right[1], sharex=axHv)

    # (a) the hypervolume and the gain over the window
    axHv.plot(gens, _values(records, "hv"), color=PALETTE[0], linewidth=2,
              marker="o", markersize=3, label="hypervolume")
    _style(axHv, "hypervolume (0 to 1)")
    axHv.set_title("(a) hypervolume of the feasible designs", loc="left",
                   fontsize=10, color=INK)
    minimum = last.get("min_generations")
    for axis in (axHv, axGain):
        if minimum is not None:
            axis.axvline(minimum, color=INK, linewidth=1.0,
                         linestyle=(0, (1, 2)),
                         label="min_generations %d" % minimum
                         if axis is axHv else None)
        _mark_resumes(axis, resumes, label=axis is axHv)
    _legend(axHv, loc="lower right")
    plt_hide(axHv)

    gains = _values(records, "gain", 100.0)
    tol = last.get("hv_tol")
    finite = [g for g in gains if g == g]
    if finite:
        top = max(finite)
        if tol is not None:
            top = min(top, max(10.0 * 100.0 * tol, 1.0))
            top = max(top, 3.0 * 100.0 * tol)
        bottom = min(0.0, min(finite))
        bottom = max(bottom, -top)
        span = (top - bottom) or 1.0
        clipped = [min(max(g, bottom), top) if g == g else g for g in gains]
        axGain.plot(gens, clipped, color=PALETTE[1], linewidth=2,
                    marker="s", markersize=3,
                    label="gain over %s gen" % last.get("window", "?"))
        # a gain outside the axis is drawn at its edge with an open
        # triangle
        cut = [(n, c) for n, g, c in zip(gens, gains, clipped)
               if g == g and g != c]
        if cut:
            axGain.plot([n for n, _ in cut], [c for _, c in cut],
                        linestyle="none", marker="^", markersize=6,
                        markerfacecolor=SURFACE, markeredgecolor=PALETTE[1],
                        label="more than %.3g %% (cut)" % top)
        # room above the line for the legend (one row)
        axGain.set_ylim(bottom - 0.05 * span, top + 0.75 * span)
    else:
        _note(axGain, "no gain yet (the window is not full)")
    if tol is not None:
        axGain.axhline(100.0 * tol, color=INK, linewidth=1.0,
                       label="hv_tol %g %%" % (100.0 * tol))
    _style(axGain, "gain (%)")
    axGain.set_xlabel("generation", color=INK)
    if finite or tol is not None:
        _legend(axGain, loc="upper right", ncols=3, fontsize=7,
                borderaxespad=0.2, handlelength=1.5, columnspacing=1.0)

    # (b) the feasible designs
    series = (("n_feasible", "feasible kept (pop and da)"),
              ("n_feasible_evaluated", "feasible of the evaluated designs"),
              ("n_new_nondominated", "new non-dominated"))
    shown = False
    highest = 0.0
    for k, (key, label) in enumerate(series):
        values = _values(records, key)
        if all(v != v for v in values):
            continue
        axFeas.plot(gens, values, color=PALETTE[k], linewidth=2,
                    marker=MARKERS[k], markersize=3, label=label)
        highest = max([highest] + [v for v in values if v == v])
        shown = True
    _mark_resumes(axFeas, resumes)
    _style(axFeas, "designs")
    axFeas.yaxis.set_major_locator(MaxNLocator(integer=True))
    # the top 30 % of the panel is empty, for the legend: the kept
    # designs stay near the population size, at the top of the data
    axFeas.set_ylim(bottom=0, top=max(1.0, highest) * 1.3)
    axFeas.set_title("(b) feasible and new non-dominated designs",
                     loc="left", fontsize=10, color=INK)
    if shown:
        _legend(axFeas, loc="upper left")
    axFeas.set_xlabel("generation", color=INK)

    # (c) the best feasible value of each objective / its limit
    limits = progress["limits"]
    shown = False
    if limits:
        for k, (key, name, unit) in enumerate(OBJECTIVES):
            values = []
            for record in records:
                best = record.get("best")
                if best and best.get(key) is not None and limits.get(key):
                    values.append(best[key] / limits[key])
                else:
                    values.append(float("nan"))
            if all(v != v for v in values):
                continue
            axBest.plot(gens, values, color=PALETTE[k], linewidth=2,
                        marker=MARKERS[k], markersize=3,
                        label="%s (limit %g%s)" % (name, limits[key], unit))
            shown = True
        axBest.axhline(1.0, color=INK, linewidth=1.0, linestyle=(0, (4, 3)))
        axBest.text(0.995, 1.0, "limit", transform=axBest.get_yaxis_transform(),
                    ha="right", va="bottom", color=MUTED, fontsize=8)
        axBest.set_ylim(0.0, 1.12)
    if not shown:
        _note(axBest, "no best values in progress.jsonl"
              if limits else "no limits found")
    else:
        _legend(axBest, loc="upper right", bbox_to_anchor=(1.0, 0.86),
                ncols=2)
    _mark_resumes(axBest, resumes)
    _style(axBest, "best value / limit")
    axBest.set_title("(c) best feasible value of each objective",
                     loc="left", fontsize=10, color=INK)
    axBest.set_xlabel("generation", color=INK)

    # (d) the outcomes and the time of each generation
    names = list(evaluation.BUCKETS)
    if not any((r.get("outcomes") or {}).get("bug") for r in records):
        names.remove("bug")
    counted = [r for r in records if r.get("outcomes")]
    if counted:
        x = [r["generation"] for r in counted]
        base = [0] * len(counted)
        edge = SURFACE if len(counted) <= 80 else "none"
        for k, name in enumerate(names):
            heights = [r["outcomes"].get(name, 0) for r in counted]
            axOut.bar(x, heights, bottom=base, width=0.85, color=PALETTE[k],
                      edgecolor=edge, linewidth=0.6, label=name)
            base = [b + h for b, h in zip(base, heights)]
        _legend(axOut, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    else:
        _note(axOut, "no outcome counts")
    _mark_resumes(axOut, resumes)
    _style(axOut, "designs")
    axOut.yaxis.set_major_locator(MaxNLocator(integer=True))
    axOut.set_title("(d) outcomes of the evaluated designs", loc="left",
                    fontsize=10, color=INK)
    plt_hide(axOut)

    minutes = _values(records, "gen_seconds", 1.0 / 60.0)
    if any(m == m for m in minutes):
        axTime.plot(gens, minutes, color=INK, linewidth=1.5, marker="o",
                    markersize=2.5)
        axTime.set_ylim(bottom=0)
    else:
        _note(axTime, "no generation times in progress.jsonl")
    _mark_resumes(axTime, resumes)
    _style(axTime, "time (min)")
    axTime.set_xlabel("generation", color=INK)

    _draw_front(fig, outer[:, 2], progress.get("front"))

    axHv.xaxis.set_major_locator(MaxNLocator(integer=True))
    title = "%s   generation %d   hypervolume %.4g" % (
        os.path.basename(os.path.abspath(progress["folder"])),
        last["generation"], last.get("hv", 0.0))
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, color=INK)
    fig.text(0.01, 0.955, state_text(last)[:150], ha="left", fontsize=9,
             color=MUTED)
    fig.get_layout_engine().set(rect=(0, 0, 1, 0.95))
    return fig


# (e) the front in all four objectives: GDOP, HDOP and dV on the three
# axes and the number of satellites T as the colour (one blue from light,
# few satellites, to dark, many). front is the dict of load_front or None
def _draw_front(fig, cell, front):
    from matplotlib.colors import LinearSegmentedColormap

    axis = fig.add_subplot(cell, projection="3d")
    axis.set_facecolor(SURFACE)
    title = "(e) front of the feasible designs"
    if front is None or not len(front["F"]):
        axis.text2D(0.5, 0.5, "no front: evaluations.jsonl or settings.yaml"
                    " is missing" if front is None else
                    "no feasible design yet", transform=axis.transAxes,
                    ha="center", color=MUTED, fontsize=8)
    else:
        F = front["F"]
        title += "\n%d non-dominated of %d feasible" % (
            len(F), front["n_feasible"])
        ramp = LinearSegmentedColormap.from_list(
            "satellites", ("#b9d6f6", PALETTE[0], "#0c2f66"))
        points = axis.scatter(F[:, 0], F[:, 1], F[:, 2], c=F[:, 3],
                              cmap=ramp, s=16, depthshade=False,
                              edgecolors=SURFACE, linewidths=0.3)
        bar = fig.colorbar(points, ax=axis, shrink=0.55, pad=0.1,
                           location="bottom")
        bar.set_label("satellites (T)", color=INK, fontsize=9)
        bar.ax.tick_params(labelsize=8, colors=MUTED)
        bar.outline.set_visible(False)
    axis.set_xlabel("GDOP", color=INK, fontsize=9)
    axis.set_ylabel("HDOP", color=INK, fontsize=9)
    axis.set_zlabel("dV (km/s/yr)", color=INK, fontsize=9)
    axis.tick_params(labelsize=7, colors=MUTED)
    for pane in (axis.xaxis, axis.yaxis, axis.zaxis):
        pane.set_pane_color((1.0, 1.0, 1.0, 0.0))
        pane._axinfo["grid"]["color"] = GRID
    axis.view_init(elev=22, azim=-58)
    # a little smaller than the cell, so the axis labels are not cut
    axis.set_box_aspect(None, zoom=0.85)
    axis.set_title(title, loc="left", fontsize=10, color=INK)
    return axis


# hides the generation labels of an upper axis that shares x with the
# axis below it
def plt_hide(axis):
    axis.tick_params(labelbottom=False)


# raised when the progress file has no complete line
class NoProgressError(ValueError):
    pass


# writes the figure of folder to output. The file is written to a
# temporary file in the same folder, which then replaces output, so a
# viewer never reads half a file
def render(folder, output):
    progress = load_progress(folder)
    if not progress["records"]:
        raise NoProgressError("%s has no progress lines yet" %
                              os.path.join(folder, PROGRESS_FILE))
    progress["front"] = load_front(folder, progress["records"])
    fig = draw(progress)
    target = os.path.abspath(output)
    handle, temporary = tempfile.mkstemp(
        prefix=".progress-", suffix=".png", dir=os.path.dirname(target))
    try:
        with os.fdopen(handle, "wb") as stream:
            fig.savefig(stream, format="png", dpi=DPI, facecolor=SURFACE)
        os.replace(temporary, target)
    except BaseException:
        if os.path.exists(temporary):
            os.remove(temporary)
        raise
    return target


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Draw the progress of a run of main.py as a PNG file.")
    parser.add_argument("folder", metavar="GENERATIONS_DIR",
                        help="the generations folder of the run")
    parser.add_argument("--output", metavar="FILE.png", default=None,
                        help="the PNG file (default: "
                        "GENERATIONS_DIR/progress.png)")
    parser.add_argument("--watch", metavar="SECONDS", type=float,
                        default=None,
                        help="draw the file again every SECONDS seconds "
                        "until Ctrl+C")
    args = parser.parse_args(argv)
    if args.output is None:
        args.output = os.path.join(args.folder, "progress.png")
    if args.watch is not None and args.watch <= 0:
        parser.error("--watch must be more than 0")
    return args


# the text of the error when matplotlib is not installed
NO_MATPLOTLIB = ("progress.py needs matplotlib. Run it with the dependency "
                 "group \"plot\": uv run --group plot python progress.py "
                 "GENERATIONS_DIR")


def main(argv=None, sleep=time.sleep):
    try:
        _main(argv, sleep)
    except ModuleNotFoundError as error:
        if error.name != "matplotlib" and not (
                error.name or "").startswith("matplotlib."):
            raise
        raise SystemExit(NO_MATPLOTLIB)


def _main(argv, sleep):
    args = parse_args(argv)
    if args.watch is None:
        if not os.path.exists(os.path.join(args.folder, PROGRESS_FILE)):
            raise SystemExit("%s does not exist" %
                             os.path.join(args.folder, PROGRESS_FILE))
        try:
            print(render(args.folder, args.output))
        except NoProgressError as error:
            raise SystemExit(str(error))
        return
    # with --watch, a run that has not written its first line yet is
    # waited for
    try:
        while True:
            try:
                path = render(args.folder, args.output)
            except NoProgressError as error:
                path = str(error)
            print("%s  %s" % (time.strftime("%H:%M:%S"), path), flush=True)
            sleep(args.watch)
    except KeyboardInterrupt:
        print("stopped", file=sys.stderr)


if __name__ == "__main__":
    main()
