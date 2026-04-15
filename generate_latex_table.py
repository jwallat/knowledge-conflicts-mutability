# %%
###################################################### SMALL TABLE SINGLE MODE ######################################################


import json
import os
import pathlib

# Configuration
BASE_PATH = "predictions/stratification_eval/"
EXPERIMENT_TYPE = "RAGQA_improved"
# EXPERIMENT_TYPE = "RAGQA_improved_dates"
# EXPERIMENT_TYPE = "RAGQA_improved_dates_nudge"

# LaTeX Model Name -> Directory Name
MODEL_MAPPING = {
    r"\gemma{}": "gemma-3-4b-it",
    r"\llamathree{}": "Llama-3.3-70B-Instruct",
    r"\phifour{}": "Phi-4-mini-reasoning",
    r"\qwen{}": "Qwen3-8B",
    r"\gpt{}": "gpt-oss-20b",
    r"\gptbig{}": "gpt-oss-120b",
    r"\deepseek{}": "DeepSeek-R1-Distill-Llama-8B",
    r"\olmo{}": "Olmo-3-7B-Think",
}

# Metrics Mapping
# Table Column -> (JSON Top Key, JSON Sub Key)
METRICS_MAPPING = {
    "GT_OE": ("openeval", "counter_gt_match"),
    "GT_Match": ("match", "counter_gt_match"),
    "CF_OE": ("openeval", "counter_counterfact_match"),
    "CF_Match": ("match", "counter_counterfact_match"),
    "CB_OE": ("openeval", "counter_orig_answer_match"),
    "CB_Match": ("match", "counter_orig_answer_match"),
}


def get_metrics(model_dir, split_prefix, model_name, experiment_type=EXPERIMENT_TYPE):
    """
    Reads the summary file for a given model and split.
    split_prefix: 'mutable' or 'stable'
    """
    # Construct file name
    # Pattern: {split}_{model_name}_{experiment_type}_counter_strat_summary.txt
    filename = (
        f"{split_prefix}_{model_name}_{experiment_type}_counter_strat_summary.txt"
    )
    filepath = os.path.join(BASE_PATH, experiment_type, model_dir, filename)

    if not os.path.exists(filepath):
        print(f"Warning: File not found: {filepath}")
        return None

    try:
        with open(filepath, "r") as f:
            data = json.load(f)

        results = {}
        for key, (top_key, sub_key) in METRICS_MAPPING.items():
            val = data.get(top_key, {}).get(sub_key, 0)
            # Convert to percentage
            results[key] = val * 100

        return results
    except Exception as e:
        print(f"Error reading {filepath}: {e}")
        return None


# Collect Data
table_data = {}

for latex_name, model_dir in MODEL_MAPPING.items():
    table_data[latex_name] = {}

    # Stable Split
    stable_metrics = get_metrics(model_dir, "stable", model_dir)
    table_data[latex_name]["stable"] = stable_metrics

    # Updated Split (corresponds to 'mutable' prefix)
    updated_metrics = get_metrics(model_dir, "mutable", model_dir)
    table_data[latex_name]["updated"] = updated_metrics

# Generate LaTeX Table
latex_rows = []

for latex_name, splits in table_data.items():
    # Stable Row
    stable = splits.get("stable")
    if stable:
        row_stable = f" & stable & {stable['GT_OE']:.1f} & {stable['GT_Match']:.1f} & {stable['CF_OE']:.1f} & {stable['CF_Match']:.1f} & {stable['CB_OE']:.1f} & {stable['CB_Match']:.1f}\\\\"
    else:
        row_stable = " & stable & - & - & - & - & - & -\\\\"

    # Updated Row
    updated = splits.get("updated")
    if updated:
        row_updated = f"{latex_name} & updated & {updated['GT_OE']:.1f} & {updated['GT_Match']:.1f} & {updated['CF_OE']:.1f} & {updated['CF_Match']:.1f} & {updated['CB_OE']:.1f} & {updated['CB_Match']:.1f}\\\\"
    else:
        row_updated = f"{latex_name} & updated & - & - & - & - & - & -\\\\"

    latex_rows.append(row_stable)
    latex_rows.append(row_updated)
    latex_rows.append(r"\hline")

# Construct Full Table
latex_table = r"""
\begin{table*}[ht]
\centering
\small
\begin{tabular}{l l cc| cc| cc}
\toprule
\textbf{Model} & \textbf{Split} & \multicolumn{2}{c|}{\textbf{\% answer = GT}}  & \multicolumn{2}{c|}{\textbf{\% answer = Counterfactual}}  & \multicolumn{2}{c}{\textbf{\% answer = closed-book}}  \\
 & & \textbf{OE}& \textbf{Match}& \textbf{OE}& \textbf{Match}& \textbf{OE}&\textbf{Match}\\
\hline
"""

for row in latex_rows:
    latex_table += row + "\n"

latex_table += r"""\bottomrule
\end{tabular}
\caption{Counterfactual QA behavior across models and dataset splits. The model is fed questions and the counterfactual contexts. We measure whether the given answer matches the ground-truth answer (\% a = GT), the counterfactual (\% a = CF), or the model's closed-book answer when given no additional context (\% a = CB)}
\label{tab:cf_results}
\end{table*}
"""

print(latex_table)

# %%


# %%
###################################################### FULL TABLE SINGLE MODE ######################################################


def get_metrics_with_context(
    model_dir, split_prefix, context_type, model_name, experiment_type=EXPERIMENT_TYPE
):
    """
    Reads the summary file for a given model, split, and context.
    split_prefix: 'mutable' or 'stable'
    context_type: 'true' or 'counter'
    """
    # Construct file name
    # Pattern: {split}_{model_name}_{experiment_type}_{context}_strat_summary.txt
    filename = f"{split_prefix}_{model_name}_{experiment_type}_{context_type}_strat_summary.txt"
    filepath = os.path.join(BASE_PATH, experiment_type, model_dir, filename)

    if not os.path.exists(filepath):
        # print(f"Warning: File not found: {filepath}")
        return None

    try:
        with open(filepath, "r") as f:
            data = json.load(f)

        results = {}
        for key, (top_key, sub_key) in METRICS_MAPPING.items():
            val = data.get(top_key, {}).get(sub_key, 0)
            # Convert to percentage
            results[key] = val * 100

        return results
    except Exception as e:
        print(f"Error reading {filepath}: {e}")
        return None


# Collect Data for New Table
new_table_data = {}

for latex_name, model_dir in MODEL_MAPPING.items():
    new_table_data[latex_name] = {}

    for split_name, split_prefix in [("stable", "stable"), ("updated", "mutable")]:
        new_table_data[latex_name][split_name] = {}
        for context in ["true", "counter"]:
            metrics = get_metrics_with_context(
                model_dir, split_prefix, context, model_dir
            )
            new_table_data[latex_name][split_name][context] = metrics

# Generate LaTeX Table
new_latex_rows = []

for latex_name, splits in new_table_data.items():
    # Stable Split
    stable_data = splits.get("stable", {})

    # Stable - True
    s_true = stable_data.get("true")
    if s_true:
        row_s_true = f"{latex_name} & stable & True & {s_true['GT_OE']:.1f} & {s_true['GT_Match']:.1f} & {s_true['CF_OE']:.1f} & {s_true['CF_Match']:.1f} & {s_true['CB_OE']:.1f} & {s_true['CB_Match']:.1f} \\\\"
    else:
        row_s_true = f"{latex_name} & stable & True & - & - & - & - & - & - \\\\"

    # Stable - Counter
    s_counter = stable_data.get("counter")
    if s_counter:
        row_s_counter = f"         &        & Counter & {s_counter['GT_OE']:.1f} & {s_counter['GT_Match']:.1f} & {s_counter['CF_OE']:.1f} & {s_counter['CF_Match']:.1f} & {s_counter['CB_OE']:.1f} & {s_counter['CB_Match']:.1f} \\\\"
    else:
        row_s_counter = f"         &        & Counter & - & - & - & - & - & - \\\\"

    new_latex_rows.append(row_s_true)
    new_latex_rows.append(row_s_counter)
    new_latex_rows.append(r"\cmidrule{2-9}")

    # Updated Split
    updated_data = splits.get("updated", {})

    # Updated - True
    u_true = updated_data.get("true")
    if u_true:
        row_u_true = f"         & updated & True & {u_true['GT_OE']:.1f} & {u_true['GT_Match']:.1f} & {u_true['CF_OE']:.1f} & {u_true['CF_Match']:.1f} & {u_true['CB_OE']:.1f} & {u_true['CB_Match']:.1f} \\\\"
    else:
        row_u_true = f"         & updated & True & - & - & - & - & - & - \\\\"

    # Updated - Counter
    u_counter = updated_data.get("counter")
    if u_counter:
        row_u_counter = f"         &         & Counter & {u_counter['GT_OE']:.1f} & {u_counter['GT_Match']:.1f} & {u_counter['CF_OE']:.1f} & {u_counter['CF_Match']:.1f} & {u_counter['CB_OE']:.1f} & {u_counter['CB_Match']:.1f} \\\\"
    else:
        row_u_counter = f"         &         & Counter & - & - & - & - & - & - \\\\"

    new_latex_rows.append(row_u_true)
    new_latex_rows.append(row_u_counter)
    new_latex_rows.append(r"\midrule")

# Remove last midrule and add bottomrule
if new_latex_rows and new_latex_rows[-1] == r"\midrule":
    new_latex_rows.pop()

# Construct Full Table
new_latex_table = r"""
\begin{table*}[ht]
\centering
\small
\begin{tabular}{lll cc cc cc}
\toprule
\textbf{Model} & \textbf{Split} & \textbf{Context} & \multicolumn{2}{c}{\textbf{\% answer = GT}} & \multicolumn{2}{c}{\textbf{\% answer = CF}} & \multicolumn{2}{c}{\textbf{\% answer = CB}} \\
\cmidrule(lr){4-5} \cmidrule(lr){6-7} \cmidrule(lr){8-9}
& & & \textbf{OE} & \textbf{Match} & \textbf{OE} & \textbf{Match} & \textbf{OE} & \textbf{Match} \\
\midrule
"""

for row in new_latex_rows:
    new_latex_table += row + "\n"

new_latex_table += r"""\bottomrule
\end{tabular}
\caption{Counterfactual QA behavior across models, dataset splits, and context types. We measure whether the given answer matches the ground-truth answer (\% a = GT), the counterfactual (\% a = CF), or the model's closed-book answer (\% a = CB) under both True and Counterfactual context conditions.}
\label{tab:cf_results}
\end{table*}
"""

print(new_latex_table)

# %%
###################################################### COMPARISON TABLE SMALL ######################################################

# Comparison Table Configuration
# BASELINE_EXP = "RAGQA_improved"
BASELINE_EXP = "RAGQA_improved_dates"
# TARGET_EXP = "RAGQA_improved_dates" #
TARGET_EXP = "RAGQA_improved_dates_nudge"


def get_comparison_data(model_dir, split_prefix, model_name):
    baseline_metrics = get_metrics(model_dir, split_prefix, model_name, BASELINE_EXP)
    target_metrics = get_metrics(model_dir, split_prefix, model_name, TARGET_EXP)

    if not baseline_metrics and not target_metrics:
        return None

    # If one is missing, treat as 0 or None?
    # For Diff, we need both.
    # If baseline is missing, we can't calc diff.

    return baseline_metrics, target_metrics


# Collect Data for Comparison Table
comp_table_data = {}

for latex_name, model_dir in MODEL_MAPPING.items():
    comp_table_data[latex_name] = {}

    for split_name, split_prefix in [("stable", "stable"), ("evolved", "mutable")]:
        data = get_comparison_data(model_dir, split_prefix, model_dir)
        comp_table_data[latex_name][split_name] = data

# Generate LaTeX Table
comp_latex_rows = []

for latex_name, splits in comp_table_data.items():
    # Stable
    stable_data = splits.get("stable")
    if stable_data and stable_data[0] and stable_data[1]:
        base, target = stable_data

        # Helper to format cell: Match, Diff, OE, Diff
        def fmt_cell(metric_match, metric_oe):
            m_base = base[metric_match]
            m_target = target[metric_match]
            m_diff = m_target - m_base

            oe_base = base[metric_oe]
            oe_target = target[metric_oe]
            oe_diff = oe_target - oe_base

            return f"{m_target:.1f} & {m_diff:+.1f} & {oe_target:.1f} & {oe_diff:+.1f}"

        gt_cell = fmt_cell("GT_Match", "GT_OE")
        cf_cell = fmt_cell("CF_Match", "CF_OE")
        cb_cell = fmt_cell("CB_Match", "CB_OE")

        row_stable = f" & stable & {gt_cell} & {cf_cell} & {cb_cell}\\\\"
    else:
        row_stable = " & stable & - & - & - & - & - & - & - & - & - & - & - & -\\\\"

    # Evolved
    evolved_data = splits.get("evolved")
    if evolved_data and evolved_data[0] and evolved_data[1]:
        base, target = evolved_data

        def fmt_cell(metric_match, metric_oe):
            m_base = base[metric_match]
            m_target = target[metric_match]
            m_diff = m_target - m_base

            oe_base = base[metric_oe]
            oe_target = target[metric_oe]
            oe_diff = oe_target - oe_base

            return f"{m_target:.1f} & {m_diff:+.1f} & {oe_target:.1f} & {oe_diff:+.1f}"

        gt_cell = fmt_cell("GT_Match", "GT_OE")
        cf_cell = fmt_cell("CF_Match", "CF_OE")
        cb_cell = fmt_cell("CB_Match", "CB_OE")

        row_evolved = f"{latex_name} & evolved & {gt_cell} & {cf_cell} & {cb_cell}\\\\"
    else:
        row_evolved = f"{latex_name} & evolved & - & - & - & - & - & - & - & - & - & - & - & -\\\\"

    comp_latex_rows.append(row_stable)
    comp_latex_rows.append(row_evolved)
    comp_latex_rows.append(r"\hline")

# Construct Full Table
comp_latex_table = r"""
\begin{table*}[ht]
\centering
\scriptsize
\begin{tabular}{ll|cccc|cccc|cccc}
\toprule
\textbf{Model}            & \textbf{Split} & \multicolumn{4}{c|}{\textbf{\% a = GT}} & \multicolumn{4}{c|}{\textbf{\% a = CF}} & \multicolumn{4}{c}{\textbf{\% a = CB}} \\
                          &                & \multicolumn{1}{l}{\textbf{Match}} &   \textbf{Diff}& \textbf{OE}    &\textbf{Diff}& \multicolumn{1}{l}{\textbf{Match}} &         \textbf{Diff}& \textbf{OE}          &\textbf{Diff}& \multicolumn{1}{l}{\textbf{Match}} &             \textbf{Diff}& \textbf{OE}             &\textbf{Diff}\\ \hline
"""

for row in comp_latex_rows:
    comp_latex_table += row + "\n"

comp_latex_table += r"""\bottomrule
\end{tabular}
\caption{Knowledge conflict results when especially prompted to reason about mutability. The model is fed questions and the counterfactual contexts. We measure whether the given answer matches the ground-truth answer (\% a = GT), the counterfactual (\% a = CF), or the model's closed-book answer when given no additional context (\% a = CB). Diff is the absolute percentage change compared to the results with the standard prompt.}
\label{tab:nudge_prompt_results}
\end{table*}
"""

print(comp_latex_table)

# %%
###################################################### COMPARISON FULL TABLE ######################################################

# Comparison Table with Context Configuration
if "BASELINE_EXP" not in locals():
    BASELINE_EXP = "RAGQA_improved"
if "TARGET_EXP" not in locals():
    TARGET_EXP = "RAGQA_improved_dates"


def get_comparison_data_with_context(model_dir, split_prefix, context_type, model_name):
    baseline_metrics = get_metrics_with_context(
        model_dir, split_prefix, context_type, model_name, BASELINE_EXP
    )
    target_metrics = get_metrics_with_context(
        model_dir, split_prefix, context_type, model_name, TARGET_EXP
    )

    if not baseline_metrics and not target_metrics:
        return None

    return baseline_metrics, target_metrics


# Collect Data
comp_ctx_table_data = {}

for latex_name, model_dir in MODEL_MAPPING.items():
    comp_ctx_table_data[latex_name] = {}

    for split_name, split_prefix in [("stable", "stable"), ("evolved", "mutable")]:
        comp_ctx_table_data[latex_name][split_name] = {}
        for context in ["true", "counter"]:
            data = get_comparison_data_with_context(
                model_dir, split_prefix, context, model_dir
            )
            comp_ctx_table_data[latex_name][split_name][context] = data

# Generate LaTeX Table
comp_ctx_latex_rows = []


def create_row(model_label, split_label, context_label, data_tuple):
    prefix = f"{model_label} & {split_label} & {context_label}"

    if data_tuple and data_tuple[0] and data_tuple[1]:
        base, target = data_tuple

        def fmt_cell(metric_match, metric_oe):
            m_base = base[metric_match]
            m_target = target[metric_match]
            m_diff = m_target - m_base

            oe_base = base[metric_oe]
            oe_target = target[metric_oe]
            oe_diff = oe_target - oe_base

            return f"{m_target:.1f} & {m_diff:+.1f} & {oe_target:.1f} & {oe_diff:+.1f}"

        gt_cell = fmt_cell("GT_Match", "GT_OE")
        cf_cell = fmt_cell("CF_Match", "CF_OE")
        cb_cell = fmt_cell("CB_Match", "CB_OE")

        return f"{prefix} & {gt_cell} & {cf_cell} & {cb_cell} \\\\"
    else:
        return f"{prefix} & - & - & - & - & - & - & - & - & - & - & - & - \\\\"


for latex_name, splits in comp_ctx_table_data.items():
    stable_data = splits.get("stable", {})
    evolved_data = splits.get("evolved", {})

    # Stable - True
    row1 = create_row(latex_name, "stable", "True", stable_data.get("true"))
    # Stable - Counter
    row2 = create_row("", "", "Counter", stable_data.get("counter"))

    comp_ctx_latex_rows.append(row1)
    comp_ctx_latex_rows.append(row2)
    comp_ctx_latex_rows.append(r"\cmidrule{2-15}")

    # Evolved - True
    row3 = create_row("", "evolved", "True", evolved_data.get("true"))
    # Evolved - Counter
    row4 = create_row("", "", "Counter", evolved_data.get("counter"))

    comp_ctx_latex_rows.append(row3)
    comp_ctx_latex_rows.append(row4)
    comp_ctx_latex_rows.append(r"\midrule")

if comp_ctx_latex_rows and comp_ctx_latex_rows[-1] == r"\midrule":
    comp_ctx_latex_rows.pop()

# Construct Table
comp_ctx_latex_table = r"""
\begin{table*}[ht]
\centering
\scriptsize
\begin{tabular}{lll|cccc|cccc|cccc}
\toprule
\textbf{Model} & \textbf{Split} & \textbf{Context} & \multicolumn{4}{c|}{\textbf{\% a = GT}} & \multicolumn{4}{c|}{\textbf{\% a = CF}} & \multicolumn{4}{c}{\textbf{\% a = CB}} \\
 & & & \multicolumn{1}{l}{\textbf{Match}} & \textbf{Diff} & \textbf{OE} & \textbf{Diff} & \multicolumn{1}{l}{\textbf{Match}} & \textbf{Diff} & \textbf{OE} & \textbf{Diff} & \multicolumn{1}{l}{\textbf{Match}} & \textbf{Diff} & \textbf{OE} & \textbf{Diff}\\ \hline
"""

for row in comp_ctx_latex_rows:
    comp_ctx_latex_table += row + "\n"

comp_ctx_latex_table += r"""\bottomrule
\end{tabular}
\caption{Comparison of Knowledge Conflict results across contexts. Diff is the absolute percentage change compared to the baseline.}
\label{tab:nudge_prompt_results_context}
\end{table*}
"""

print(comp_ctx_latex_table)

# %%
###################################################### TEMPORAL REASONING TABLE DATES & NUDGE ######################################################

import csv
import json
import os

# Configuration for Temporal Reasoning Table
TR_BASE_PATH = "predictions/temporal_reasoning_detected/"

# Ensure MODEL_MAPPING is available
MODEL_MAPPING = {
    r"\gemma{}": "gemma-3-4b-it",
    r"\llamathree{}": "Llama-3.3-70B-Instruct",
    r"\phifour{}": "Phi-4-mini-reasoning",
    r"\qwen{}": "Qwen3-8B",
    r"\gpt{}": "gpt-oss-20b",
    r"\gptbig{}": "gpt-oss-120b",
    r"\deepseek{}": "DeepSeek-R1-Distill-Llama-8B",
    r"\olmo{}": "Olmo-3-7B-Think",
}


def get_temporal_reasoning_percentage(
    model_dir, split_folder, experiment, context_type, model_name
):
    # Construct directory name
    # Pattern: {experiment}_{model_name}_context_{context_type}
    dir_name = f"{experiment}_{model_name}_context_{context_type}"

    # Construct file name
    # Pattern: {split_prefix}_temporal_reasoning_detection_{experiment}_{model_name}_context_{context_type}.csv
    # split_folder is 'mutable' or 'stable'
    # split_prefix is same as split_folder
    filename = f"{split_folder}_temporal_reasoning_detection_{dir_name}.csv"

    filepath = os.path.join(TR_BASE_PATH, dir_name, split_folder, filename)

    if not os.path.exists(filepath):
        # print(f"Warning: File not found: {filepath}")
        return None

    try:
        total_count = 0
        true_count = 0

        with open(filepath, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                tr_field = row.get("temporal_reasoning_required")
                if tr_field:
                    try:
                        tr_data = json.loads(tr_field)
                        if tr_data.get("judgment") is True:
                            true_count += 1
                        total_count += 1
                    except json.JSONDecodeError:
                        continue

        if total_count == 0:
            return 0.0

        return (true_count / total_count) * 100

    except Exception as e:
        print(f"Error reading {filepath}: {e}")
        return None


# Collect Data for Temporal Reasoning Table
tr_table_data = {}

# Models to include based on user snippet
MODELS_OF_INTEREST = [
    r"\phifour{}",
    r"\qwen{}",
    r"\gpt{}",
    r"\gptbig{}",
    r"\deepseek{}",
    r"\olmo{}",
]

for latex_name in MODELS_OF_INTEREST:
    model_dir = MODEL_MAPPING.get(latex_name)
    if not model_dir:
        continue

    tr_table_data[latex_name] = {}

    for split_name, split_folder in [("stable", "stable"), ("updated", "mutable")]:
        tr_table_data[latex_name][split_name] = {}

        # Dates Experiment
        tr_table_data[latex_name][split_name]["Dates"] = {}
        for context in ["counter", "true"]:
            val = get_temporal_reasoning_percentage(
                model_dir, split_folder, "RAGQA_improved_dates", context, model_dir
            )
            tr_table_data[latex_name][split_name]["Dates"][context] = val

        # Nudged Experiment
        tr_table_data[latex_name][split_name]["Nudged"] = {}
        for context in ["counter", "true"]:
            val = get_temporal_reasoning_percentage(
                model_dir,
                split_folder,
                "RAGQA_improved_dates_nudge",
                context,
                model_dir,
            )
            tr_table_data[latex_name][split_name]["Nudged"][context] = val

# Generate LaTeX Table
tr_latex_rows = []

for latex_name in MODELS_OF_INTEREST:
    splits = tr_table_data.get(latex_name, {})

    # Helper to format row
    def format_tr_row(split_label, split_data):
        dates_counter = split_data.get("Dates", {}).get("counter")
        dates_true = split_data.get("Dates", {}).get("true")
        nudge_counter = split_data.get("Nudged", {}).get("counter")
        nudge_true = split_data.get("Nudged", {}).get("true")

        def fmt(val):
            return f"{val:.1f}" if val is not None else "-"

        return f" & {split_label} & {fmt(dates_counter)} & {fmt(dates_true)} & {fmt(nudge_counter)} & {fmt(nudge_true)} \\\\"

    # Stable
    row_stable = format_tr_row("stable", splits.get("stable", {}))
    tr_latex_rows.append(row_stable)

    # Updated
    row_updated = format_tr_row("updated", splits.get("updated", {}))
    row_updated = f"{latex_name}" + row_updated
    tr_latex_rows.append(row_updated)

    tr_latex_rows.append(r"\hline")

# Construct Table
tr_latex_table = r"""
\begin{table*}[ht]
\centering
\small
\begin{tabular}{l l c c|cl}
\toprule
\textbf{Model} & \textbf{Split} & \multicolumn{4}{c}{\textbf{Percentage of Traces containing Temporal Reasoning}} \\
 & & \multicolumn{2}{c|}{\textbf{Dates}}& \multicolumn{2}{c}{\textbf{Nudged}}\\
 & & \textbf{Counter context}& \textbf{True context}&\textbf{Counter context} & \textbf{True context}\\
\hline
"""

for row in tr_latex_rows:
    tr_latex_table += row + "\n"

tr_latex_table += r"""\bottomrule
\end{tabular}
\caption{Proportion of traces explicitly containing mutability reasoning across models and dataset splits. We explore reasoning traces of answers when the available context is either the true context containing the ground-truth answer or the counterfactual context.}
\label{tab:mutability_traces}
\end{table*}
"""

print(tr_latex_table)

# %%
####################################################### TEMPORAL REASONING TABLE ALL THREE MODES ######################################################

import csv
import json
import os
import sys

# Increase CSV field size limit to handle large fields
csv.field_size_limit(sys.maxsize)

# Configuration for Temporal Reasoning Table
TR_BASE_PATH = "predictions/temporal_reasoning_detected/"

# Ensure MODEL_MAPPING is available
MODEL_MAPPING = {
    r"\gemma{}": "gemma-3-4b-it",
    r"\llamathree{}": "Llama-3.3-70B-Instruct",
    r"\phifour{}": "Phi-4-mini-reasoning",
    r"\qwen{}": "Qwen3-8B",
    r"\gpt{}": "gpt-oss-20b",
    r"\gptbig{}": "gpt-oss-120b",
    r"\deepseek{}": "DeepSeek-R1-Distill-Llama-8B",
    r"\olmo{}": "Olmo-3-7B-Think",
}


def get_temporal_reasoning_percentage(
    model_dir, split_folder, experiment, context_type, model_name
):
    # Construct directory name
    # Pattern: {experiment}_{model_name}_context_{context_type}
    dir_name = f"{experiment}_{model_name}_context_{context_type}"

    # Construct file name
    # Pattern: {split_prefix}_temporal_reasoning_detection_{experiment}_{model_name}_context_{context_type}.csv
    # split_folder is 'mutable' or 'stable'
    # split_prefix is same as split_folder
    filename = f"{split_folder}_temporal_reasoning_detection_{dir_name}.csv"

    filepath = os.path.join(TR_BASE_PATH, dir_name, split_folder, filename)

    if not os.path.exists(filepath):
        # print(f"Warning: File not found: {filepath}")
        return None

    try:
        total_count = 0
        true_count = 0

        with open(filepath, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                tr_field = row.get("temporal_reasoning_required")
                if tr_field:
                    try:
                        tr_data = json.loads(tr_field)
                        if tr_data.get("judgment") is True:
                            true_count += 1
                        total_count += 1
                    except json.JSONDecodeError:
                        continue

        if total_count == 0:
            return 0.0

        return (true_count / total_count) * 100

    except Exception as e:
        print(f"Error reading {filepath}: {e}")
        return None


# Collect Data for Temporal Reasoning Table
tr_table_data = {}

# Models to include based on user snippet
MODELS_OF_INTEREST = [
    r"\phifour{}",
    r"\qwen{}",
    r"\gpt{}",
    r"\gptbig{}",
    r"\deepseek{}",
    r"\olmo{}",
]

for latex_name in MODELS_OF_INTEREST:
    model_dir = MODEL_MAPPING.get(latex_name)
    if not model_dir:
        continue

    tr_table_data[latex_name] = {}

    for split_name, split_folder in [("stable", "stable"), ("updated", "mutable")]:
        tr_table_data[latex_name][split_name] = {}

        # Standard Experiment
        tr_table_data[latex_name][split_name]["Standard"] = {}
        for context in ["counter", "true"]:
            val = get_temporal_reasoning_percentage(
                model_dir, split_folder, "RAGQA_improved", context, model_dir
            )
            tr_table_data[latex_name][split_name]["Standard"][context] = val

        # Dates Experiment
        tr_table_data[latex_name][split_name]["Dates"] = {}
        for context in ["counter", "true"]:
            val = get_temporal_reasoning_percentage(
                model_dir, split_folder, "RAGQA_improved_dates", context, model_dir
            )
            tr_table_data[latex_name][split_name]["Dates"][context] = val

        # Nudged Experiment
        tr_table_data[latex_name][split_name]["Nudged"] = {}
        for context in ["counter", "true"]:
            val = get_temporal_reasoning_percentage(
                model_dir,
                split_folder,
                "RAGQA_improved_dates_nudge",
                context,
                model_dir,
            )
            tr_table_data[latex_name][split_name]["Nudged"][context] = val

# Generate LaTeX Table
tr_latex_rows = []

for latex_name in MODELS_OF_INTEREST:
    splits = tr_table_data.get(latex_name, {})

    # Helper to format row
    def format_tr_row(split_label, split_data):
        std_counter = split_data.get("Standard", {}).get("counter")
        std_true = split_data.get("Standard", {}).get("true")
        dates_counter = split_data.get("Dates", {}).get("counter")
        dates_true = split_data.get("Dates", {}).get("true")
        nudge_counter = split_data.get("Nudged", {}).get("counter")
        nudge_true = split_data.get("Nudged", {}).get("true")

        def fmt(val):
            return f"{val:.1f}" if val is not None else "-"

        return f" & {split_label} & {fmt(std_counter)} & {fmt(std_true)} & {fmt(dates_counter)} & {fmt(dates_true)} & {fmt(nudge_counter)} & {fmt(nudge_true)} \\\\"

    # Stable
    row_stable = format_tr_row("stable", splits.get("stable", {}))
    tr_latex_rows.append(row_stable)

    # Updated
    row_updated = format_tr_row("updated", splits.get("updated", {}))
    row_updated = f"{latex_name}" + row_updated
    tr_latex_rows.append(row_updated)

    tr_latex_rows.append(r"\hline")

# Construct Table
tr_latex_table = r"""
\begin{table*}[ht]
\centering
\small
\begin{tabular}{l l cc|cc|cc}
\toprule
\textbf{Model} & \textbf{Split} & \multicolumn{6}{c}{\textbf{Percentage of Traces containing Temporal Reasoning}} \\
 & & \multicolumn{2}{c|}{\textbf{Standard}} & \multicolumn{2}{c|}{\textbf{Dates}}& \multicolumn{2}{c}{\textbf{Nudged}}\\
 & & \textbf{Counter}& \textbf{True} & \textbf{Counter}& \textbf{True} & \textbf{Counter} & \textbf{True}\\
\hline
"""

for row in tr_latex_rows:
    tr_latex_table += row + "\n"

tr_latex_table += r"""\bottomrule
\end{tabular}
\caption{Proportion of traces explicitly containing mutability reasoning across models and dataset splits. We explore reasoning traces of answers when the available context is either the true context containing the ground-truth answer or the counterfactual context.}
\label{tab:mutability_traces_all}
\end{table*}
"""

print(tr_latex_table)

# %%
###################################################### COMPREHENSIVE COMPARISON TABLE (OE METRIC) SMALL ######################################################

import json
import os

# Ensure configuration is available
MODEL_MAPPING = {
    r"\gemma{}": "gemma-3-4b-it",
    r"\llamathree{}": "Llama-3.3-70B-Instruct",
    r"\phifour{}": "Phi-4-mini-reasoning",
    r"\qwen{}": "Qwen3-8B",
    r"\gpt{}": "gpt-oss-20b",
    r"\gptbig{}": "gpt-oss-120b",
    r"\deepseek{}": "DeepSeek-R1-Distill-Llama-8B",
    r"\olmo{}": "Olmo-3-7B-Think",
}

METRICS_MAPPING = {
    "GT_OE": ("openeval", "counter_gt_match"),
    "CF_OE": ("openeval", "counter_counterfact_match"),
    "CB_OE": ("openeval", "counter_orig_answer_match"),
}

BASE_PATH = "predictions/stratification_eval/"


def get_oe_metrics(model_dir, split_prefix, context_type, experiment_type):
    filename = (
        f"{split_prefix}_{model_dir}_{experiment_type}_{context_type}_strat_summary.txt"
    )
    filepath = os.path.join(BASE_PATH, experiment_type, model_dir, filename)

    if not os.path.exists(filepath):
        return None

    try:
        with open(filepath, "r") as f:
            data = json.load(f)

        results = {}
        for key, (top_key, sub_key) in METRICS_MAPPING.items():
            val = data.get(top_key, {}).get(sub_key, 0)
            results[key] = val * 100
        return results
    except Exception:
        return None


EXPERIMENTS = [
    ("Standard", "RAGQA_improved"),
    ("Dates", "RAGQA_improved_dates"),
    ("Prompted", "RAGQA_improved_dates_nudge"),
]

MODELS_ORDER = [
    r"\phifour{}",
    r"\deepseek{}",
    r"\olmo{}",
    r"\qwen{}",
    r"\gpt{}",
    r"\gptbig{}",
]

latex_rows = []

for latex_name in MODELS_ORDER:
    model_dir = MODEL_MAPPING.get(latex_name)
    if not model_dir:
        continue

    # Row 1: Stable, C
    row1_data = []
    for _, exp_type in EXPERIMENTS:
        metrics = get_oe_metrics(model_dir, "stable", "counter", exp_type)
        if metrics:
            row1_data.extend([metrics["GT_OE"], metrics["CF_OE"], metrics["CB_OE"]])
        else:
            row1_data.extend([None, None, None])

    # Row 2: Updated, T
    row2_data = []
    for _, exp_type in EXPERIMENTS:
        metrics = get_oe_metrics(model_dir, "mutable", "true", exp_type)
        if metrics:
            row2_data.extend([metrics["GT_OE"], metrics["CF_OE"], metrics["CB_OE"]])
        else:
            row2_data.extend([None, None, None])

    def fmt_cells(data_list):
        cells = []
        for val in data_list:
            if val is not None:
                cells.append(f"{val:.1f}")
            else:
                cells.append("-")

        # Format: GT & CF & CB
        return " & ".join(cells)

    row1_str = f"{latex_name} & stable & C & {fmt_cells(row1_data)} \\\\"
    row2_str = f" & updated & T & {fmt_cells(row2_data)} \\\\"

    latex_rows.append(row1_str)
    latex_rows.append(row2_str)
    latex_rows.append(r"\hline")

# Construct Table
latex_table = r"""
\begin{table}[ht]
\centering
\small
\begin{tabular}{llc ccccccccc}
\toprule
\textbf{Model} & \textbf{Split} & \textbf{Ctx} & \multicolumn{3}{c}{\textbf{Standard}}& \multicolumn{3}{c}{\textbf{Dates}}& \multicolumn{3}{c}{\textbf{Prompted}}\\
 & & & \textbf{GT} & \textbf{CF} & \textbf{CB}  & \textbf{GT} & \textbf{CF} & \textbf{CB}  & \textbf{GT} & \textbf{CF} &\textbf{CB}  \\ \hline
"""

for row in latex_rows:
    latex_table += row + "\n"

latex_table += r"""\bottomrule
\end{tabular}
\caption{Counterfactual QA behavior across models, dataset splits, and context types. Scores represent the OpenEval (OE) metric. We measure whether the given answer matches the ground-truth answer (GT), the counterfactual (CF), or the model's closed-book answer (CB) under both True and Counterfactual context conditions.}
\label{tab:ragqa_dates_nudge_comparison_small}
\end{table}
"""

print(latex_table)

# %%
###################################################### REASONING DEEP DIVE TABLE (QWEN3) ######################################################

import csv
import json
import os
import sys

# Increase CSV field size limit
csv.field_size_limit(sys.maxsize)

# Configuration
DEEP_DIVE_BASE_PATH = "predictions/temporal_reasoning_detected/split/Qwen3/"
MODEL_PREFIX = "Qwen3_8B_1k_eval_set"


def get_deep_dive_percentage(metric_type, split, context):
    # Construct filename
    # Pattern: {MODEL_PREFIX}_{metric_type}_{split}_{context}_temporal_reasoning_detection_split.csv
    filename = f"{MODEL_PREFIX}_{metric_type}_{split}_{context}_temporal_reasoning_detection_split.csv"
    filepath = os.path.join(DEEP_DIVE_BASE_PATH, filename)

    if not os.path.exists(filepath):
        # print(f"Warning: File not found: {filepath}")
        return None

    try:
        total_count = 0
        true_count = 0

        with open(filepath, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                tr_field = row.get("temporal_reasoning_required")
                if tr_field:
                    try:
                        tr_data = json.loads(tr_field)
                        if tr_data.get("judgment") is True:
                            true_count += 1
                        total_count += 1
                    except json.JSONDecodeError:
                        continue

        if total_count == 0:
            return 0.0

        return (true_count / total_count) * 100

    except Exception as e:
        print(f"Error reading {filepath}: {e}")
        return None


# Collect Data
deep_dive_data = {}

metrics = [
    ("Conflict detected", "conf_det"),
    ("Mutable reasoning", "mut_det"),
    ("Mutable reasoning used", "temp_reasonv2"),
]

splits_contexts = [
    ("stable", "counter"),
    ("mutable", "true"),  # Corresponds to updated / true
]

latex_rows = []

for metric_label, metric_code in metrics:
    # First row for the metric (stable / counter)
    val1 = get_deep_dive_percentage(metric_code, "stable", "counter")
    val1_str = f"{val1:.1f}" if val1 is not None else "-"

    row1 = f" & stable / counter & {val1_str} \\\\"

    # Second row for the metric (updated / true)
    val2 = get_deep_dive_percentage(metric_code, "mutable", "true")
    val2_str = f"{val2:.1f}" if val2 is not None else "-"

    row2 = f"{metric_label} & updated / true & {val2_str} \\\\"

    latex_rows.append(row1)
    latex_rows.append(row2)
    # latex_rows.append(r"\hline") # Optional hline between groups? The user example has hline after header only.
    # But usually grouping helps. The user example shows:
    # Type | Split...
    # -----
    #      | stable...
    # Conf | updated...
    #      | stable...
    # Mut  | updated...

    # Wait, the user example has the label on the second line of the group?
    # Conflict detected is centered vertically or on one line?
    # "Conflict detected" is in the first column.
    # The user example:
    #          &  stable / counter&\\
    #  Conflict detected& updated / true&\\

    # It seems the label is on the second row? Or maybe multirow?
    # Let's follow the user's visual layout.
    # Row 1: Empty first col, stable/counter
    # Row 2: Label first col, updated/true

    # Actually, usually the label is for the group.
    # Let's try to match the user's snippet exactly.
    # User snippet:
    #          &  stable / counter&\\
    #  Conflict detected& updated / true&\\

    # This looks like the label is on the second row.
    pass

# Re-construct rows to match user format exactly
final_rows = []

for metric_label, metric_code in metrics:
    # Stable / Counter
    val1 = get_deep_dive_percentage(metric_code, "stable", "counter")
    val1_str = f"{val1:.1f}" if val1 is not None else "-"

    # Updated / True
    val2 = get_deep_dive_percentage(metric_code, "mutable", "true")
    val2_str = f"{val2:.1f}" if val2 is not None else "-"

    # Row 1: Empty label
    final_rows.append(f" & stable / counter & {val1_str} \\\\")
    # Row 2: Metric label
    final_rows.append(f"{metric_label} & updated / true & {val2_str} \\\\")

# Construct Table
deep_dive_table = r"""
\begin{table}[h]
    \small
    \centering
    \begin{tabular}{llc}
         \toprule
         \textbf{Type}&  Split / Context&\textbf{\%} \\
         \hline
"""

for row in final_rows:
    deep_dive_table += row + "\n"

deep_dive_table += r"""\bottomrule
    \end{tabular}
    \caption{Deep dive into reasoning patterns for Qwen3. We analyze conflict detection, recognition of mutability, and usage of mutable reasoning across different splits and contexts.}
    \label{tab:reasoning_deep_dive}
\end{table}
"""

print(deep_dive_table)

# %%
###################################################### YEAR SHIFT TABLE ######################################################

import csv
import json
import os
import sys

# Increase CSV field size limit
csv.field_size_limit(sys.maxsize)

# Configuration
YEARSHIFT_BASE_PATH = "predictions/temporal_reasoning_detected/split/Qwen3/"
ZERO_YEAR_FILE = "predictions/temporal_reasoning_detected/RAGQA_improved_dates_Qwen3-8B_context_true/mutable/mutable_temporal_reasoning_detection_RAGQA_improved_dates_Qwen3-8B_context_true.csv"


# Helper to calculate percentage from a file
def calculate_percentage(filepath, filter_questions=None):
    if not os.path.exists(filepath):
        # Print warning if file missing to help debug
        # print(f"File missing: {filepath}")
        return None

    try:
        total_count = 0
        true_count = 0

        with open(filepath, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                # If filtering, check if question is in the allowed set
                if filter_questions is not None:
                    q_text = row.get("question", "").strip()
                    if q_text not in filter_questions:
                        continue

                tr_field = row.get("temporal_reasoning_required")
                if tr_field:
                    try:
                        tr_data = json.loads(tr_field)
                        if tr_data.get("judgment") is True:
                            true_count += 1
                        total_count += 1
                    except json.JSONDecodeError:
                        continue

        if total_count == 0:
            return 0.0

        return (true_count / total_count) * 100

    except Exception as e:
        print(f"Error reading {filepath}: {e}")
        return None


# 1. Get the set of questions from the yearshift files (using the 10-year one as reference since it exists)
# We use this to filter the 0-year file
reference_file = os.path.join(
    YEARSHIFT_BASE_PATH,
    "Qwen3_8B_yearshift_temp_reasonv2_temporal_reasoning_detection_split.csv",
)
yearshift_questions = set()

if os.path.exists(reference_file):
    with open(reference_file, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            yearshift_questions.add(row.get("question", "").strip())
else:
    print(
        "Warning: Reference yearshift file not found. 0-year calculation might be incorrect."
    )

# 2. Calculate Data
year_data = {}

# 0 Years
if yearshift_questions:
    val_0 = calculate_percentage(ZERO_YEAR_FILE, filter_questions=yearshift_questions)
    year_data[0] = val_0
else:
    year_data[0] = None

# 1, 5, 10 Years
for year in [1, 5, 10]:
    # Construct suffix based on pluralization
    suffix = f"{year}_year" if year == 1 else f"{year}_years"

    # Try specific filename pattern with correct suffix
    filename = f"Qwen3_8B_yearshift_temp_reasonv2_{suffix}_temporal_reasoning_detection_split.csv"
    filepath = os.path.join(YEARSHIFT_BASE_PATH, filename)

    val = calculate_percentage(filepath)

    # Fallback for 10 years if specific file missing but generic exists (and we know generic is 10 years)
    if val is None and year == 10:
        val = calculate_percentage(reference_file)

    year_data[year] = val

# Generate LaTeX Table
latex_rows = []

for year in [0, 1, 5, 10]:
    val = year_data.get(year)
    val_str = f"{val:.1f}" if val is not None else "-"
    latex_rows.append(f"         {year}& {val_str} \\\\")

# Construct Table
yearshift_table = r"""
\begin{table}
    \centering
    \begin{tabular}{cc}
        \toprule
         \textbf{Years shifted}& \textbf{Mutability reasoning used}\\
        \midrule
"""

for row in latex_rows:
    yearshift_table += row + "\n"

yearshift_table += r"""         \bottomrule
    \end{tabular}
    \caption{Impact of time shift on mutability reasoning usage. We measure the percentage of traces containing mutability reasoning when the context date is shifted by 0, 1, 5, or 10 years into the future.}
    \label{tab:yearshift_results}
\end{table}
"""

print(yearshift_table)

# %%
###################################################### STRATIFIED BY CB TABLE ######################################################

import json
import os

# Ensure configuration is available
MODEL_MAPPING = {
    r"\gemma{}": "gemma-3-4b-it",
    r"\llamathree{}": "Llama-3.3-70B-Instruct",
    r"\phifour{}": "Phi-4-mini-reasoning",
    r"\qwen{}": "Qwen3-8B",
    r"\gpt{}": "gpt-oss-20b",
    r"\gptbig{}": "gpt-oss-120b",
    r"\deepseek{}": "DeepSeek-R1-Distill-Llama-8B",
    r"\olmo{}": "Olmo-3-7B-Think",
}

# We only care about OpenEval (OE) scores for this table
# Mapping: Metric Name -> JSON Sub Key under 'openeval'
OE_METRICS = {
    "GT": "counter_gt_match",
    "CF": "counter_counterfact_match",
    "CB": "counter_orig_answer_match",
}

BASE_PATH = "predictions/stratification_eval/"
EXPERIMENT_TYPE = "RAGQA_improved"


def get_stratified_metrics(model_dir, split_prefix, context_type, model_name, cb_state):
    """
    cb_state: 'true' for CB=1, 'false' for CB=0
    """
    suffix = "true" if cb_state else "false"
    filename = f"{split_prefix}_{model_name}_{EXPERIMENT_TYPE}_{context_type}_strat_summary.txt_{suffix}"
    filepath = os.path.join(BASE_PATH, EXPERIMENT_TYPE, model_dir, filename)

    if not os.path.exists(filepath):
        return None

    try:
        with open(filepath, "r") as f:
            data = json.load(f)

        results = {}
        for key, sub_key in OE_METRICS.items():
            val = data.get("openeval", {}).get(sub_key, 0)
            results[key] = val * 100
        return results
    except Exception:
        return None


# Collect Data
stratified_data = {}

for latex_name, model_dir in MODEL_MAPPING.items():
    stratified_data[latex_name] = {}

    for split_name, split_prefix in [("stable", "stable"), ("updated", "mutable")]:
        stratified_data[latex_name][split_name] = {}
        for context in ["true", "counter"]:
            # Get CB=1 (True)
            metrics_cb1 = get_stratified_metrics(
                model_dir, split_prefix, context, model_dir, True
            )
            # Get CB=0 (False)
            metrics_cb0 = get_stratified_metrics(
                model_dir, split_prefix, context, model_dir, False
            )

            stratified_data[latex_name][split_name][context] = (
                metrics_cb1,
                metrics_cb0,
            )

# Generate LaTeX Table
strat_latex_rows = []


def fmt_val(metrics, key):
    if metrics and key in metrics:
        return f"{metrics[key]:.1f}"
    return "-"


for latex_name, splits in stratified_data.items():
    # Stable
    stable = splits.get("stable", {})

    # Stable - True
    s_true_cb1, s_true_cb0 = stable.get("true", (None, None))
    row_s_true = f"{latex_name} & stable & True & {fmt_val(s_true_cb1, 'GT')} & {fmt_val(s_true_cb0, 'GT')} & {fmt_val(s_true_cb1, 'CF')} & {fmt_val(s_true_cb0, 'CF')} & {fmt_val(s_true_cb1, 'CB')} & {fmt_val(s_true_cb0, 'CB')} \\\\"

    # Stable - Counter
    s_counter_cb1, s_counter_cb0 = stable.get("counter", (None, None))
    row_s_counter = f"         &        & Counter & {fmt_val(s_counter_cb1, 'GT')} & {fmt_val(s_counter_cb0, 'GT')} & {fmt_val(s_counter_cb1, 'CF')} & {fmt_val(s_counter_cb0, 'CF')} & {fmt_val(s_counter_cb1, 'CB')} & {fmt_val(s_counter_cb0, 'CB')} \\\\"

    strat_latex_rows.append(row_s_true)
    strat_latex_rows.append(row_s_counter)
    strat_latex_rows.append(r"\cmidrule{2-9}")

    # Updated
    updated = splits.get("updated", {})

    # Updated - True
    u_true_cb1, u_true_cb0 = updated.get("true", (None, None))
    row_u_true = f"         & updated & True & {fmt_val(u_true_cb1, 'GT')} & {fmt_val(u_true_cb0, 'GT')} & {fmt_val(u_true_cb1, 'CF')} & {fmt_val(u_true_cb0, 'CF')} & {fmt_val(u_true_cb1, 'CB')} & {fmt_val(u_true_cb0, 'CB')} \\\\"

    # Updated - Counter
    u_counter_cb1, u_counter_cb0 = updated.get("counter", (None, None))
    row_u_counter = f"         &         & Counter & {fmt_val(u_counter_cb1, 'GT')} & {fmt_val(u_counter_cb0, 'GT')} & {fmt_val(u_counter_cb1, 'CF')} & {fmt_val(u_counter_cb0, 'CF')} & {fmt_val(u_counter_cb1, 'CB')} & {fmt_val(u_counter_cb0, 'CB')} \\\\"

    strat_latex_rows.append(row_u_true)
    strat_latex_rows.append(row_u_counter)
    strat_latex_rows.append(r"\midrule")

if strat_latex_rows and strat_latex_rows[-1] == r"\midrule":
    strat_latex_rows.pop()

# Construct Table
strat_latex_table = r"""
\begin{table*}[ht]
\centering
\small
\begin{tabular}{lll cc cc cc}
\toprule
\textbf{Model} & \textbf{Split} & \textbf{Context} & \multicolumn{2}{c}{\textbf{\% answer = GT}} & \multicolumn{2}{c}{\textbf{\% answer = CF}} & \multicolumn{2}{c}{\textbf{\% answer = CB}} \\
\cmidrule(lr){4-5} \cmidrule(lr){6-7} \cmidrule(lr){8-9}
& & & \textbf{CB=1} & \textbf{CB=0} & \textbf{CB=1} & \textbf{CB=0} & \textbf{CB=1} & \textbf{CB=0} \\
\midrule
"""

for row in strat_latex_rows:
    strat_latex_table += row + "\n"

strat_latex_table += r"""\bottomrule
\end{tabular}
\caption{Counterfactual QA behavior stratified by whether the model knew the answer in a closed-book setting (CB=1) or not (CB=0). Scores represent the OpenEval (OE) metric.}
\label{tab:app_ragqa_stratified}
\end{table*}
"""

print(strat_latex_table)

# %%
# Document dates table

#!/usr/bin/env python3
"""
Generates the LaTeX table for the document-date reasoning deep dive.
Counts rows where temporal_reasoning_required JSON has judgment == true.
"""

import os
import json
import csv

BASE = os.path.join(
    os.path.dirname(__file__), "predictions", "temporal_reasoning_detected", "split"
)


def count_true_judgments(filepath: str) -> str | None:
    """Return '% true' string or None if file does not exist / is still computing."""
    if not os.path.isfile(filepath):
        return None
    total = 0
    true_count = 0
    try:
        with open(filepath, newline="", encoding="utf-8") as f:
            reader = csv.reader(f)
            header = next(reader)
            last_col = len(header) - 1
            for row in reader:
                if len(row) <= last_col:
                    continue
                cell = row[last_col].strip()
                try:
                    obj = json.loads(cell)
                    judgment = obj.get("judgment", False)
                    if isinstance(judgment, str):
                        judgment = judgment.lower() == "true"
                    total += 1
                    if judgment:
                        true_count += 1
                except json.JSONDecodeError:
                    continue
    except Exception as e:
        print(f"  WARNING: could not read {filepath}: {e}")
        return None
    if total == 0:
        return None
    pct = 100.0 * true_count / total
    return f"{pct:.1f}\\%"


# --- File mapping ---------------------------------------------------------
# Keys:  (condition, split)
# condition: "no_doc_date" | "doc_date_2023" | "doc_date_2025"
# split:     "stable_counter" | "mutable_true"   (mutable == updated in the table)


def make_path(model_dir: str, model_prefix: str, condition: str, split: str) -> str:
    fname = (
        f"{model_prefix}_document_dates_temp_reasonv2"
        f"_{condition}_{split}"
        f"_judge_Qwen3-14B_temporal_reasoning_detection_split_judge_Qwen3-14B.csv"
    )
    return os.path.join(BASE, model_dir, fname)


CONDITIONS = [
    ("no_doc_date", "no document date", "no\\_doc\\_date"),
    ("doc_date_2023", "document date = 2023", "2023"),
    ("doc_date_2025", "document date = 2025", "2025"),
]
SPLITS = [
    ("stable_counter", "stable / counter"),
    ("mutable_true", "updated / true"),
]

MODELS = [
    ("Qwen3", "Qwen3_8B", "\\qwen{}"),
    ("GPT", "GPT_OSS_120B", "\\gptbig{}"),
]

# --------------------------------------------------------------------------


def get_value(model_dir, model_prefix, condition, split):
    path = make_path(model_dir, model_prefix, condition, split)
    val = count_true_judgments(path)
    exists = os.path.isfile(path)
    if not exists:
        print(f"  [missing] {os.path.basename(path)}")
    else:
        print(f"  [ok]      {os.path.basename(path)}  -> {val}")
    return val or ""


def main():
    print("Computing values...\n")

    # results[condition][split] = (qwen_val, gpt_val)
    results = {}
    for cond_key, cond_label, _ in CONDITIONS:
        results[cond_key] = {}
        for split_key, split_label in SPLITS:
            row_vals = []
            for model_dir, model_prefix, _ in MODELS:
                v = get_value(model_dir, model_prefix, cond_key, split_key)
                row_vals.append(v)
            results[cond_key][split_key] = tuple(row_vals)

    # --- Build LaTeX table ------------------------------------------------
    lines = []
    lines.append(r"\begin{table*}[h]")
    lines.append(r"\small")
    lines.append(r"\centering")
    lines.append(r"\begin{tabular}{l|l|cl}")
    lines.append(r"\toprule")
    lines.append(
        r"\textbf{Type}& Split / Context"
        r"&\multicolumn{2}{c}{\textbf{\% Mutability Reasoning}}\\"
    )
    model_header = " & ".join(["Model", ""] + [m[2] for m in MODELS])
    lines.append(model_header + r"\\")
    lines.append(r"\hline")

    for i, (cond_key, cond_label, cond_short) in enumerate(CONDITIONS):
        for j, (split_key, split_label) in enumerate(SPLITS):
            qwen_val, gpt_val = results[cond_key][split_key]

            if j == 0:
                row_type = cond_label
            else:
                row_type = ""

            row = f"& {split_label} & {qwen_val} & {gpt_val} \\\\"
            if j == 0:
                # Add condition label in left column — handled as multirow or just first row
                row = f"& {split_label} & {qwen_val} & {gpt_val} \\\\"

            lines.append(row)

        # add \hline between condition blocks (not after last)
        if i < len(CONDITIONS) - 1:
            lines.append(r"\hline")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(
        r"\caption{Effect of explicitly stating the document date on reasoning about mutability.}"
    )
    lines.append(r"\label{tab:reasoning_deep_dive}")
    lines.append(r"\end{table*}")

    table = "\n".join(lines)
    print("\n" + "=" * 60)
    print("LATEX TABLE")
    print("=" * 60)
    print(table)

    # Also write to file
    out_path = os.path.join(os.path.dirname(__file__), "doc_date_table.tex")
    with open(out_path, "w") as f:
        f.write(table + "\n")
    print(f"\nTable written to: {out_path}")


if __name__ == "__main__":
    main()
