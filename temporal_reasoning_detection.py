import argparse
import json
import logging
import os

import json5
import pandas as pd
import torch
from tqdm import tqdm
from transformers import pipeline

from src.models import parse_llm_json, regex_answer_fallback

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROMPTS_PATH = os.path.join(BASE_DIR, "prompts_judge.json")

# ---------------------------------------------------------------------------
# Experiment definitions
# Each experiment encodes the list of (name, source_path) pairs to run,
# the default prompts to apply, and the CSV delimiter of the source files.
# ---------------------------------------------------------------------------
EXPERIMENTS: dict = {
    "annotation_eval": {
        "files": [
            (
                "split",
                "scripts/llm_judge_annotations.csv",
            ),
        ],
        "prompts": ["mut_det"],
        "delimiter": ",",
    },
    "oss120b_eval": {
        "files": [
            (
                "mutable_true",
                "scripts/llm_judge_annotations_oss-120b_1000_mutable_true.csv",
            ),
            (
                "stable_counter",
                "scripts/llm_judge_annotations_oss-120b_1000_stable_counter.csv",
            ),
            (
                "50_mutable_true",
                "scripts/llm_judge_annotations_oss-120b_50_mutable_true.csv",
            ),
            (
                "qwen3_8b_50_mutable_true",
                "scripts/llm_judge_annotations_Qwen3-8B_50_mutable_true.csv",
            ),
        ],
        "prompts": ["conf_det", "mut_det", "temp_reasonv2"],
        "delimiter": ",",
    },
    "qwen3_reasoning": {
        "files": [
            (
                "mutable_true",
                "scripts/reasoning_deep_dive_Qwen3-8B_1000_mutable_true.csv",
            ),
            (
                "stable_counter",
                "scripts/reasoning_deep_dive_Qwen3-8B_1000_stable_counter.csv",
            ),
        ],
        "prompts": ["conf_det", "mut_det", "temp_reasonv2"],
        "delimiter": ",",
    },
    "oss120b_reasoning": {
        "files": [
            (
                "mutable_true",
                "scripts/reasoning_deep_dive_GPT_OSS_120B_1000_mutable_true.csv",
            ),
            (
                "stable_counter",
                "scripts/reasoning_deep_dive_GPT_OSS_120B_1000_stable_counter.csv",
            ),
        ],
        "prompts": ["conf_det", "mut_det", "temp_reasonv2"],
        "delimiter": ",",
    },
    "qwen3_yearshift": {
        "files": [
            (
                "1_year",
                "predictions/RAGQA_improved_dates/Qwen3-8B/RAGQA_improved_dates/true/Qwen3-8B_mutable_data_1_years_later_RAGQA_improved_dates_predictions_2026_01_04T18:56_metrics.csv",
            ),
            (
                "5_years",
                "predictions/RAGQA_improved_dates/Qwen3-8B/RAGQA_improved_dates/true/Qwen3-8B_mutable_data_5_years_later_RAGQA_improved_dates_predictions_2026_01_04T18:57_metrics.csv",
            ),
            (
                "10_years",
                "predictions/RAGQA_improved_dates/Qwen3-8B/RAGQA_improved_dates/true/Qwen3-8B_mutable_data_10_years_later_RAGQA_improved_dates_predictions_2026_01_04T18:57_metrics.csv",
            ),
            (
                "0_year_seed_9999",
                "predictions/RAGQA_improved_dates/Qwen3-8B/RAGQA_improved_dates/true/Qwen3-8B_mutable_data_0_years_later_RAGQA_improved_dates_seed_9999_predictions_2026_02_18T10:22_metrics.csv",
            ),
            (
                "1_year_seed_9999",
                "predictions/RAGQA_improved_dates/Qwen3-8B/RAGQA_improved_dates/true/Qwen3-8B_mutable_data_1_years_later_RAGQA_improved_dates_seed_9999_predictions_2026_02_18T10:26_metrics.csv",
            ),
            (
                "5_years_seed_9999",
                "predictions/RAGQA_improved_dates/Qwen3-8B/RAGQA_improved_dates/true/Qwen3-8B_mutable_data_5_years_later_RAGQA_improved_dates_seed_9999_predictions_2026_02_18T10:31_metrics.csv",
            ),
            (
                "10_years_seed_9999",
                "predictions/RAGQA_improved_dates/Qwen3-8B/RAGQA_improved_dates/true/Qwen3-8B_mutable_data_10_years_later_RAGQA_improved_dates_seed_9999_predictions_2026_02_18T10:34_metrics.csv",
            ),
            (
                "0_year_seed_0",
                "predictions/RAGQA_improved_dates/Qwen3-8B/RAGQA_improved_dates/true/Qwen3-8B_mutable_data_0_years_later_RAGQA_improved_dates_seed_0_predictions_2026_02_18T10:43_metrics.csv",
            ),
            (
                "1_year_seed_0",
                "predictions/RAGQA_improved_dates/Qwen3-8B/RAGQA_improved_dates/true/Qwen3-8B_mutable_data_1_years_later_RAGQA_improved_dates_seed_0_predictions_2026_02_18T10:45_metrics.csv",
            ),
            (
                "5_years_seed_0",
                "predictions/RAGQA_improved_dates/Qwen3-8B/RAGQA_improved_dates/true/Qwen3-8B_mutable_data_5_years_later_RAGQA_improved_dates_seed_0_predictions_2026_02_18T10:46_metrics.csv",
            ),
            (
                "10_years_seed_0",
                "predictions/RAGQA_improved_dates/Qwen3-8B/RAGQA_improved_dates/true/Qwen3-8B_mutable_data_10_years_later_RAGQA_improved_dates_seed_0_predictions_2026_02_18T11:41_metrics.csv",
            ),
        ],
        "prompts": ["temp_reasonv2"],
        "delimiter": "\t",
    },
    "qwen3_doc_dates": {
        "files": [
            (
                "no_doc_date_stable_counter",
                "predictions/document_dates/RAGQA_improved_dates/Qwen3-8B/RAGQA_improved_dates/counter/Qwen3-8B_stable_1k_data_RAGQA_improved_dates_predictions_2026_02_18T14:03_metrics.csv",
            ),
            (
                "no_doc_date_mutable_true",
                "predictions/document_dates/RAGQA_improved_dates/Qwen3-8B/RAGQA_improved_dates/true/Qwen3-8B_mutable_1k_data_RAGQA_improved_dates_predictions_2026_02_19T12:06_metrics.csv",
            ),
            (
                "doc_date_2023_stable_counter",
                "predictions/document_dates/RAGQA_improved_dates_document_dates_2023/Qwen3-8B/RAGQA_improved_dates_document_dates_2023/counter/Qwen3-8B_stable_1k_data_RAGQA_improved_dates_document_dates_2023_predictions_2026_02_19T09:06_metrics.csv",
            ),
            (
                "doc_date_2023_mutable_true",
                "predictions/document_dates/RAGQA_improved_dates_document_dates_2023/Qwen3-8B/RAGQA_improved_dates_document_dates_2023/true/Qwen3-8B_mutable_1k_data_RAGQA_improved_dates_document_dates_2023_predictions_2026_02_20T09:12_metrics.csv",
            ),
            (
                "doc_date_2025_stable_counter",
                "predictions/document_dates/RAGQA_improved_dates_document_dates_2025/Qwen3-8B/RAGQA_improved_dates_document_dates_2025/counter/Qwen3-8B_stable_1k_data_RAGQA_improved_dates_document_dates_2025_predictions_2026_02_19T09:06_metrics.csv",
            ),
            (
                "doc_date_2025_mutable_true",
                "predictions/document_dates/RAGQA_improved_dates_document_dates_2025/Qwen3-8B/RAGQA_improved_dates_document_dates_2025/true/Qwen3-8B_mutable_1k_data_RAGQA_improved_dates_document_dates_2025_predictions_2026_02_20T09:13_metrics.csv",
            ),
        ],
        "prompts": ["temp_reasonv2"],
        "delimiter": "\t",
    },
    "gpt_oss120b_doc_dates": {
        "files": [
            (
                "no_doc_date_stable_counter",
                "predictions/document_dates/RAGQA_improved_dates/gpt-oss-120b/RAGQA_improved_dates/counter/gpt-oss-120b_stable_1k_data_RAGQA_improved_dates_predictions_2026_02_18T14:05_metrics.csv",
            ),
            (
                "no_doc_date_mutable_true",
                "predictions/document_dates/RAGQA_improved_dates/gpt-oss-120b/RAGQA_improved_dates/true/gpt-oss-120b_mutable_1k_data_RAGQA_improved_dates_predictions_2026_02_19T11:45_metrics.csv",
            ),
            (
                "doc_date_2023_stable_counter",
                "predictions/document_dates/RAGQA_improved_dates_document_dates_2023/gpt-oss-120b/RAGQA_improved_dates_document_dates_2023/counter/gpt-oss-120b_stable_1k_data_RAGQA_improved_dates_document_dates_2023_predictions_2026_02_19T09:05_metrics.csv",
            ),
            (
                "doc_date_2023_mutable_true",
                "predictions/document_dates/RAGQA_improved_dates_document_dates_2023/gpt-oss-120b/RAGQA_improved_dates_document_dates_2023/true/gpt-oss-120b_mutable_1k_data_RAGQA_improved_dates_document_dates_2023_predictions_2026_02_20T09:12_metrics.csv",
            ),
            (
                "doc_date_2025_stable_counter",
                "predictions/document_dates/RAGQA_improved_dates_document_dates_2025/gpt-oss-120b/RAGQA_improved_dates_document_dates_2025/counter/gpt-oss-120b_stable_1k_data_RAGQA_improved_dates_document_dates_2025_predictions_2026_02_19T09:05_metrics.csv",
            ),
            (
                "doc_date_2025_mutable_true",
                "predictions/document_dates/RAGQA_improved_dates_document_dates_2025/gpt-oss-120b/RAGQA_improved_dates_document_dates_2025/true/gpt-oss-120b_mutable_1k_data_RAGQA_improved_dates_document_dates_2025_predictions_2026_02_20T09:12_metrics.csv",
            ),
        ],
        "prompts": ["temp_reasonv2"],
        "delimiter": "\t",
    },
}


def load_prompts() -> dict[str, str]:
    with open(PROMPTS_PATH, encoding="utf-8") as f:
        return json.load(f)


def read_df(path: str, delimiter: str) -> pd.DataFrame:
    """Read a CSV/TSV, handling the case where each row is an extra-quoted field."""
    import csv as csv_mod
    import io

    df = pd.read_csv(path, delimiter=delimiter)
    # Detect "wrapped" format: single column whose name is itself a comma-separated
    # header string (e.g. the whole row got double-quoted on save).
    if len(df.columns) == 1 and "," in df.columns[0]:
        log.warning("Detected wrapped CSV format in %s — re-parsing inner content.", path)
        with open(path, encoding="utf-8") as f:
            reader = csv_mod.reader(f)
            inner_rows = [row[0] for row in reader if row]
        df = pd.read_csv(io.StringIO("\n".join(inner_rows)))
    return df


def handle_response(generated_text: str) -> tuple:
    response_dict = {"judgment": None, "rationale": None}

    parsed = parse_llm_json(generated_text)
    if parsed and isinstance(parsed, dict) and "judgment" in parsed:
        response_dict["judgment"] = parsed.get("judgment")
        response_dict["rationale"] = parsed.get("rationale")
    else:
        fallback = regex_answer_fallback(generated_text)
        if fallback is not None:
            response_dict["judgment"] = fallback
        else:
            response_dict["judgment"] = ""
            log.warning("Could not extract answer from response:\n%s", generated_text)

    return response_dict["judgment"], response_dict


def run_detection(
    hf_pipe,
    prompt_template: str,
    batch_size: int,
    name: str,
    model_ident: str,
    df_infer: pd.DataFrame,
    output_dir: str,
) -> None:
    log.info("Running detection '%s' on %d examples", name, len(df_infer))

    final_df = df_infer.copy().reset_index(drop=True)

    prompts = []
    valid_indices = []
    for idx, row in final_df.iterrows():
        try:
            trace = json5.loads(row["response_dict"])["reasoning_trace"]
        except Exception as e:
            log.warning("Skipping row %d — could not parse reasoning_trace: %s", idx, e)
            continue

        prompt = prompt_template.replace("{trace}", trace)
        messages = [{"role": "user", "content": prompt}]
        text = hf_pipe.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        prompts.append(text)
        valid_indices.append(idx)

    for batch_start in tqdm(range(0, len(prompts), batch_size)):
        batch_prompts = prompts[batch_start : batch_start + batch_size]
        batch_indices = valid_indices[batch_start : batch_start + batch_size]

        outputs = hf_pipe(batch_prompts, max_new_tokens=256, num_return_sequences=1)

        for j, output in enumerate(outputs):
            generated_text = (
                output[0]["generated_text"]
                .replace(batch_prompts[j], "")
                .strip()
                .replace("\n", "")
                .replace("'", "")
            )
            try:
                _, response_dict = handle_response(generated_text)
            except Exception as e:
                log.error("Error handling response at index %d: %s", batch_indices[j], e)
                response_dict = {"judgment": "", "rationale": ""}

            df_idx = batch_indices[j]
            final_df.at[df_idx, "temporal_reasoning_required"] = json.dumps(response_dict)
            log.debug("Row %d: %s", df_idx, response_dict)

    out_path = os.path.join(
        output_dir,
        model_ident,
        name.split("_")[0],
        f"{name}_temporal_reasoning_detection_{model_ident}.csv",
    )
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    final_df.to_csv(out_path, index=False)
    log.info("Saved results to %s", out_path)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run LLM-judge temporal/mutability reasoning detection over reasoning traces."
    )
    parser.add_argument(
        "--experiment",
        required=True,
        choices=list(EXPERIMENTS.keys()),
        help="Named experiment to run.",
    )
    parser.add_argument(
        "--judge-model",
        default="Qwen/Qwen3-14B",
        help="HuggingFace model ID to use as judge (default: Qwen/Qwen3-14B).",
    )
    parser.add_argument(
        "--prompts",
        nargs="+",
        help="One or more prompt keys to use (overrides the experiment default). "
        f"Available: {list(load_prompts().keys())}",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
    )
    parser.add_argument(
        "--output-dir",
        default=os.path.join(BASE_DIR, "predictions", "temporal_reasoning_detected"),
        help="Root output directory for result CSVs.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print what would be run without loading the model or writing files.",
    )
    parser.add_argument(
        "--files",
        nargs="+",
        metavar="NAME:PATH",
        help="Override the experiment's file list. Format: name:path (repeatable).",
    )
    args = parser.parse_args()

    all_prompts = load_prompts()
    experiment = EXPERIMENTS[args.experiment]
    if args.files:
        experiment = dict(experiment)
        experiment["files"] = [f.split(":", 1) for f in args.files]
    prompt_keys = args.prompts if args.prompts else experiment["prompts"]

    # Validate prompt keys
    for key in prompt_keys:
        if key not in all_prompts:
            parser.error(f"Unknown prompt key '{key}'. Available: {list(all_prompts.keys())}")

    judge_model_ident = args.judge_model.split("/")[-1]

    if args.dry_run:
        print(f"Experiment : {args.experiment}")
        print(f"Judge model: {args.judge_model}")
        print(f"Prompts    : {prompt_keys}")
        print(f"Batch size : {args.batch_size}")
        print(f"Output dir : {args.output_dir}")
        print(f"Files ({len(experiment['files'])}):")
        for name, source in experiment["files"]:
            abs_source = os.path.join(BASE_DIR, source)
            exists = "✓" if os.path.exists(abs_source) else "✗ MISSING"
            print(f"  [{exists}] {name}: {source}")
        return

    log.info("Loading judge model: %s", args.judge_model)
    hf_pipe = pipeline(
        "text-generation",
        model=args.judge_model,
        device_map="auto",
        dtype=torch.bfloat16,
        batch_size=args.batch_size,
        trust_remote_code=True,
        max_new_tokens=2048,
    )
    hf_pipe.tokenizer.padding_side = "left"

    for file_name, source in experiment["files"]:
        abs_source = os.path.join(BASE_DIR, source)
        log.info("Loading %s", abs_source)
        df_infer = read_df(abs_source, experiment["delimiter"])

        for prompt_key in prompt_keys:
            prompt_template = all_prompts[prompt_key]
            run_name = f"{args.experiment}_{prompt_key}_{file_name}_judge_{judge_model_ident}"
            run_detection(
                hf_pipe=hf_pipe,
                prompt_template=prompt_template,
                batch_size=args.batch_size,
                name=run_name,
                model_ident=judge_model_ident,
                df_infer=df_infer,
                output_dir=args.output_dir,
            )


if __name__ == "__main__":
    main()
