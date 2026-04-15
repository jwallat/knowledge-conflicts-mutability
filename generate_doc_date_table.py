#!/usr/bin/env python3
"""
Generates the LaTeX table for the document-date reasoning deep dive.
Counts rows where temporal_reasoning_required JSON has judgment == true.
"""

import os
import json
import csv

BASE = os.path.join(
    os.path.dirname(__file__),
    "predictions", "temporal_reasoning_detected", "split"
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
    ("no_doc_date",   "no document date",      "no\\_doc\\_date"),
    ("doc_date_2023", "document date = 2023",   "2023"),
    ("doc_date_2025", "document date = 2025",   "2025"),
]
SPLITS = [
    ("stable_counter", "stable / counter"),
    ("mutable_true",   "updated / true"),
]

MODELS = [
    ("Qwen3", "Qwen3_8B",    "\\qwen{}"),
    ("GPT",   "GPT_OSS_120B","\\gptbig{}"),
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
