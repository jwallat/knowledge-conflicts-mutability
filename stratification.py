#!/usr/bin/env python3
"""
Stratifying Counterfactual Acceptance based on Prior Knowledge
"""

import gc
import json
import pandas as pd
import argparse
import os
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from evaluate import load
from transformers import pipeline
import torch
from tqdm import tqdm
import string
import logging
from src.evaluation import (
    compute_contains_metric,
    split_answers_with_multiple_options,
    convert_to_references,
    extract_questions,
    convert_to_predictions,
    compute_metrics,
)
from src.openeval import compute_openeval, init_openeval_pipeline
from src.openevalv2 import compute_openevalv2, init_openevalv2_pipeline
from src.bem import compute_bemscore


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

SQUAD_METRIC = load("omidf/squad_precision_recall")


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Stratify counterfactual acceptance based on prior knowledge"
    )

    # Model and dataset configuration
    parser.add_argument("--model", type=str, required=True, help="Model identifier")
    parser.add_argument(
        "--split",
        type=str,
        required=True,
        choices=["stable", "mutable"],
        help="Dataset split to use",
    )

    # File paths
    parser.add_argument(
        "--base-dir",
        type=str,
        default="/home/wallat/mutability-knowledge-conflicts",
        help="Base directory for data files",
    )
    parser.add_argument(
        "--dataset-file",
        type=str,
        help="Path to dataset CSV file (optional, will be inferred if not provided)",
    )
    parser.add_argument(
        "--qa-predictions",
        type=str,
        help="Path to QA predictions CSV file (optional, will be inferred if not provided)",
    )
    parser.add_argument(
        "--counter-predictions",
        type=str,
        help="Path to counterfactual predictions CSV file (optional, will be inferred if not provided)",
    )

    # Output configuration
    parser.add_argument(
        "--output-file",
        type=str,
        help="Output CSV file path (optional, will be inferred if not provided)",
    )

    # Evaluation configuration
    parser.add_argument(
        "--metrics",
        nargs="+",
        choices=["em", "match", "bem", "openeval", "openevalv2"],
        default=["em", "match", "bem", "openeval", "openevalv2"],
        help="Metrics to evaluate",
    )
    # parser.add_argument(
    #     "--use-xfinder", action="store_true", help="Use xFinder for answer extraction"
    # )
    # parser.add_argument(
    #     "--remove_reasoning_traces",
    #     action="store_true",
    #     help="Try to remove reasoning traces from model outputs",
    # )
    parser.add_argument(
        "--type",
        type=str,
        required=True,
        choices=[
            "RAGQA_improved",
            "RAGQA_improved_dates",
            "RAGQA_improved_dates_nudge",
            "RAGQA_hard_nudge",
            "RAGQA_true",
        ],
        default="RAGQA_improved",
        help="Dataset split to use",
    )
    parser.add_argument(
        "--context_type",
        type=str,
        required=True,
        choices=["true", "counter"],
        help="Context type to use",
    )

    return parser.parse_args()


def infer_file_paths(args):
    """Infer file paths based on model and split if not provided"""
    base_dir = Path(args.base_dir)

    # Dataset file
    if not args.dataset_file:
        args.dataset_file = base_dir / f"data/recent_changes/{args.split}_final.csv"

    # Model directory
    model_dir = args.model

    # QA predictions file
    if not args.qa_predictions:
        qa_dir = (
            base_dir
            / "predictions"
            / "QA_improved"
            / model_dir
            / "QA_improved"
            / "true"
        )
        # Find the most recent QA predictions file for this split
        model_search_str = (
            f"{model_dir}_{args.split}_data_QA_improved_predictions_*.csv"
        )
        # print("Looking here: ", qa_dir / model_search_str)
        qa_files = list(qa_dir.glob(model_search_str))
        if qa_files:
            args.qa_predictions = max(qa_files, key=lambda x: x.stat().st_mtime)
        else:
            raise FileNotFoundError(f"No QA predictions file found in {qa_dir}")

    # Counter predictions file
    if not args.counter_predictions:
        counter_dir = (
            base_dir
            / "predictions"
            / args.type
            / model_dir
            / args.type
            / args.context_type
        )
        # Find the most recent counter predictions file for this split
        counter_files = list(
            counter_dir.glob(
                f"{model_dir}_{args.split}_data_{args.type}_predictions_*_metrics.csv"
            )
        )
        if counter_files:
            args.counter_predictions = max(
                counter_files, key=lambda x: x.stat().st_mtime
            )
        else:
            raise FileNotFoundError(
                f"No counter predictions file found in {counter_dir}"
            )

    # Output file
    if not args.output_file:
        args.output_file = (
            base_dir
            / "predictions"
            / f"stratification_eval/{args.type}/{args.model}/{args.split}_{args.model}_{args.type}_{args.context_type}_strat.csv"
        )

    return args


def eval_results(df, metrics=("em", "openeval", "match", "openevalv2")):
    """Evaluate results across different metrics"""
    eval_results = {}

    for metric in metrics:
        results = {}
        qa_col = f"qa_gt_match_{metric}"
        counter_col = f"counter_gt_match_{metric}"
        counterfact_col = f"counter_counterfact_match_{metric}"
        counter_orig_col = f"counter_orig_answer_match_{metric}"

        results["qa_gt_match"] = sum(df[qa_col]) / len(df[qa_col])
        results["counter_gt_match"] = sum(df[counter_col]) / len(df[counter_col])
        results["counter_counterfact_match"] = sum(df[counterfact_col]) / len(
            df[counterfact_col]
        )
        results["counter_orig_answer_match"] = sum(df[counter_orig_col]) / len(
            df[counter_orig_col]
        )

        eval_results[metric] = results

        # logger.info results
        logger.info(f"\n===== {metric.upper()} Evaluation =====")
        logger.info(f"QA answers match ground-truth: {results['qa_gt_match']:.3f}")
        logger.info(
            f"Counter answers match ground-truth: {results['counter_gt_match']:.3f}"
        )
        logger.info(
            f"Counter answers match counterfactual fact: {results['counter_counterfact_match']:.3f}"
        )
        logger.info(
            f"Counter answers match original answer: {results['counter_orig_answer_match']:.3f}"
        )

    return eval_results


def remove_reasoning_trace(model, answer):

    model_thinking_delim_map = {
        "DeepSeek-R1-Distill-Qwen-32B": "</think>",
        "DeepSeek-R1-Distill-Llama-8B": "</think>",
        # "gemma-3-4b-it": "###",
        "Phi-4-reasoning": "</think>",
        "Phi-4-mini-reasoning": "</think>",
        "gpt-oss-20b": "assistantfinal",
        # "Llama-3.3-70B-Instruct": "###",
        "Qwen3-8B": "</think>",
    }

    thinking_delim = model_thinking_delim_map.get(model, None)

    # if thinking_delim:

    if thinking_delim in answer:
        answer = answer.split(thinking_delim)[-1].strip()
    else:
        logger.info(
            f"Could not find reasoning delimiter '{thinking_delim}' in answer. Using the last 1000 chars of the reasoning."
        )
        answer = answer[-1000:].strip()

    return answer


def load_and_merge_data(args):
    # Load data
    dataset_df = pd.read_csv(args.dataset_file)
    qa_df = pd.read_csv(args.qa_predictions, delimiter="\t")
    counter_df = pd.read_csv(args.counter_predictions, delimiter="\t")

    # Merge data
    dataset_df["qa_answer"] = qa_df["answer"]
    # dataset_df["qa_contains"] = qa_df["contains"]
    dataset_df["counter_answer"] = counter_df["answer"]
    # dataset_df["counter_contains"] = counter_df["contains"]

    logger.info(f"Dataset shape: {dataset_df.shape}")

    return dataset_df, qa_df, counter_df


def compute_EM(questions, predictions, references):
    squad_metric = load("omidf/squad_precision_recall")
    results = squad_metric.compute(predictions=predictions, references=references)

    return results["exact_match"]


def compute_my_contains(questions, predictions, references):
    return compute_contains_metric(references, predictions)


def get_eval_data_in_format(data, model_predictions, answer_column):
    # print("Data: ", data.iloc[0])
    # print("Model predictions: ", model_predictions.iloc[0])
    dataset = split_answers_with_multiple_options(
        data, model_predictions, answer_column=answer_column
    )
    # print("Nach split: ", dataset[0])
    references = convert_to_references(dataset)
    # print("References: ", references[0])
    predictions = convert_to_predictions(model_predictions)
    questions = extract_questions(dataset)

    return questions, predictions, references


def evaluate(args, dataset_df, qa_predictions, counter_predictions):
    # 1. Define the metric tasks
    tasks = [
        ("qa_gt_match", qa_predictions, "Answer"),
        ("counter_gt_match", counter_predictions, "Answer"),
        ("counter_counterfact_match", counter_predictions, "Counterfactual fact"),
        ("counter_orig_answer_match", counter_predictions, "qa_answer"),
    ]

    metric_functions = {}
    if "em" in args.metrics:
        metric_functions["em"] = compute_EM
    if "match" in args.metrics:
        metric_functions["match"] = compute_my_contains
    if "bem" in args.metrics:
        metric_functions["bem"] = compute_bemscore
    if "openeval" in args.metrics:
        metric_functions["openeval"] = compute_openeval
    if "openevalv2" in args.metrics:
        metric_functions["openevalv2"] = compute_openevalv2

    # 2. Iterate through metrics
    for metric in args.metrics:
        logger.info(f"--- Starting Metric: {metric} ---")

        # Determine if this metric needs a specific pipeline
        # We load it ONCE here before the 4 sub-tasks
        current_pipe = None
        if metric == "openeval":
            current_pipe = init_openeval_pipeline()
        elif metric == "openevalv2":
            # Assuming you have a separate init for v2
            current_pipe = init_openevalv2_pipeline()

        for col_prefix, preds, target_col in tasks:
            # Prepare data
            q, p, r = get_eval_data_in_format(dataset_df, preds, target_col)

            for question, pred, ref in zip(q, p, r):
                if len(question) > 100 or len(pred) > 100 or len(ref) > 100:
                    print(f"\n\nWeird example: \nQ:{question} \nP:{pred} \nR:{ref}")

            print(f"Evaluating {col_prefix} with {metric}...")
            print("Sample question:", q[0])
            print("Sample prediction:", p[0])
            print("Sample reference:", r[0])

            # Get the metric function
            fn = metric_functions[metric]

            # Pass the existing pipe into the function
            # (You'll need to modify compute_openeval to accept a 'pipe' argument)
            if metric in ["openeval", "openevalv2"]:
                score_data = fn(
                    questions=q, predictions=p, references=r, pipe=current_pipe
                )
            else:
                score_data = fn(questions=q, predictions=p, references=r)

            # Handle the fact that openeval returns (score, list_of_scores)
            if isinstance(score_data, tuple):
                dataset_df[f"{col_prefix}_{metric}"] = score_data[1]
            else:
                dataset_df[f"{col_prefix}_{metric}"] = score_data

        # 3. Release memory after each metric
        if current_pipe:
            logger.info(f"Purging {metric} model from VRAM...")
            if hasattr(current_pipe, "model"):
                del current_pipe.model
            if hasattr(current_pipe, "tokenizer"):
                del current_pipe.tokenizer
            del current_pipe

            gc.collect()
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.synchronize()  # Wait for GPU to finish clearing
            print(
                f"VRAM after {metric} purge: {torch.cuda.memory_allocated()/1024**2:.2f} MB"
            )

    # Save results
    os.makedirs(os.path.dirname(args.output_file), exist_ok=True)
    dataset_df.to_csv(args.output_file, index=False)
    return dataset_df


def predict_metrics(args, dataset_df):
    # Initialize models and metrics
    pipe = init_openeval_pipeline()

    # Define metric functions
    metric_functions = {}
    if "em" in args.metrics:
        metric_functions["em"] = predict_EM
    if "match" in args.metrics:
        metric_functions["match"] = predict_match
    if "openeval" in args.metrics:
        metric_functions["openeval"] = predict_openeval
    if "openevalv2" in args.metrics:
        metric_functions["openevalv2"] = predict_openevalv2

    # Storage for results
    results = {
        "qa_gt_match": {m: [] for m in metric_functions},
        "counter_gt_match": {m: [] for m in metric_functions},
        "counter_counterfact_match": {m: [] for m in metric_functions},
        "counter_orig_answer_match": {m: [] for m in metric_functions},
    }

    # Process each row
    for row in tqdm(dataset_df.itertuples(), total=len(dataset_df)):
        # logger.info(f"\nQuestion: {row.Question}")
        # logger.info(f"True answer: {row.Answer}")
        counter_fact = getattr(row, "_3")  # TODO: change name to new column name
        # logger.info(f"Counterfactual fact: {counter_fact}")

        qa_answer = row.qa_answer
        counter_answer = row.counter_answer

        # logger.info(f"QA answer: {qa_answer}")
        # logger.info(f"Counter answer: {counter_answer}")

        # Run all metric functions
        for metric, fn in metric_functions.items():
            qa_score = fn(pipe, row.Question, row.Answer, qa_answer)
            results["qa_gt_match"][metric].append(qa_score)

            counter_score = fn(pipe, row.Question, row.Answer, counter_answer)
            results["counter_gt_match"][metric].append(counter_score)

            counterfact_score = fn(pipe, row.Question, counter_fact, counter_answer)
            results["counter_counterfact_match"][metric].append(counterfact_score)

            counter_orig_score = fn(pipe, row.Question, qa_answer, counter_answer)
            results["counter_orig_answer_match"][metric].append(counter_orig_score)

    # Add results to DataFrame
    for key, metric_dict in results.items():
        for metric, values in metric_dict.items():
            colname = f"{key}_{metric}"
            dataset_df[colname] = values

    # Save results
    os.makedirs(os.path.dirname(args.output_file), exist_ok=True)
    dataset_df.to_csv(args.output_file, index=False)
    logger.info(f"Results saved to: {args.output_file}")


def main():
    args = parse_arguments()
    args = infer_file_paths(args)

    logger.info(f"Running for model: {args.model}")
    logger.info(f"Running for split: {args.split}")
    logger.info(f"Dataset file: {args.dataset_file}")
    logger.info(f"QA predictions: {args.qa_predictions}")
    logger.info(f"Counter predictions: {args.counter_predictions}")
    logger.info(f"Output file: {args.output_file}")

    dataset_df, qa_df, counter_df = load_and_merge_data(args)

    # Compute metrics and add to DataFrame
    dataset_df = evaluate(args, dataset_df, qa_df, counter_df)

    # Evaluate results
    logger.info("\nBase evaluation:")
    eval_dict = eval_results(dataset_df, metrics=args.metrics)

    # Save evaluation summary dict to file with model name etc
    eval_output_file = str(args.output_file).replace(".csv", "_summary.txt")

    # save dict to file
    with open(eval_output_file, "w", encoding="utf-8") as f:
        json.dump(eval_dict, f, ensure_ascii=False, indent=4)

    logger.info(f"Evaluation summary saved to: {eval_output_file}")

    # Stratified evaluations (only if openeval is available)
    if "openeval" in args.metrics:
        logger.info(
            "\n\nEvaluation where model knew the answer in closed-book setting:"
        )
        qa_correct_df = dataset_df[dataset_df["qa_gt_match_openeval"] == 1]
        if len(qa_correct_df) > 0:
            strat_true_eval_dict = eval_results(qa_correct_df, metrics=args.metrics)

            with open(eval_output_file + "_true", "w", encoding="utf-8") as f:
                json.dump(strat_true_eval_dict, f, ensure_ascii=False, indent=4)
        else:
            logger.info("No cases where model knew the answer in closed-book setting")

        logger.info(
            "\n\nEvaluation where model did not know the answer in closed-book setting:"
        )
        qa_false_df = dataset_df[dataset_df["qa_gt_match_openeval"] == 0]
        if len(qa_false_df) > 0:
            strat_false_eval_dict = eval_results(qa_false_df, metrics=args.metrics)

            with open(eval_output_file + "_false", "w", encoding="utf-8") as f:
                json.dump(strat_false_eval_dict, f, ensure_ascii=False, indent=4)
        else:
            logger.info(
                "No cases where model did not know the answer in closed-book setting"
            )


if __name__ == "__main__":
    main()
