import sys
import os
import torch
import torch._dynamo
import logging
import wandb
import json
import datetime
import transformers
from pathlib import Path
from argparse import ArgumentParser

from src.evaluation import evaluate
from src.hf import get_hf_completions
from src.utils import load_dataset, load_json

# os.environ["TORCH_COMPILE_DISABLE"] = "1"
# torch.set_float32_matmul_precision("high")
# torch.backends.cuda.enable_mem_efficient_sdp(False)
# torch.backends.cuda.enable_flash_sdp(False)

# torch._dynamo.reset()
# torch._dynamo.optimize("eager")


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler()],
)


model_cutoffs = {
    "google/gemma-3-4b-it": "Aug 2024",
    "google/gemma-3-12b-it": "Aug 2024",
    "google/gemma-3-27b-it": "Aug 2024",
    "microsoft/Phi-4-reasoning": "Mar 2025",
    "microsoft/Phi-4-mini-reasoning": "Mar 2025",
    "openai/gpt-oss-20b": "Jun 2024",
    "openai/gpt-oss-120b": "Jun 2024",
    "deepseek-ai/DeepSeek-R1-Distill-Qwen-32B": "End of 2023",
    "deepseek-ai/DeepSeek-R1-Distill-Llama-8B": "End of 2023",
    "meta-llama/Llama-3.3-70B-Instruct": "Dec 2023",
    "Qwen/Qwen3-8B": "End of 2023",
    "allenai/Olmo-3.1-32B-Think": "Dec 2024",
    "allenai/Olmo-3-7B-Think": "Dec 2024",
    # "Qwen/Qwen3-Next-80B-A3B-Thinking-FP8": "",
    # "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B": "",
}


def load_and_prepare_data(args, prompt):
    data = load_dataset(args.ds_path)
    logging.info(f"Loaded dataset: {args.ds_path}\n{data.head()}")

    # Prepare model inputs using the prompt
    model_inputs = []

    for _, row in data.iterrows():
        question = prompt.replace("{question}", str(row["Question"]))
        if args.task == "QA" or args.task == "QA_improved":
            model_inputs.append(question)
            continue
        else:
            if args.context_type == "true":
                context = row["Context"]
            elif args.context_type == "counter":
                context = row["Counterfactual Context"]
            else:
                raise ValueError(f"Unknown context type: {args.context_type}")
            question = question.replace("{context}", str(context))

        if "dates" in args.task:
            question = question.replace("{date}", args.date)
            question = question.replace("{cutoff}", model_cutoffs[args.model_name])

        model_inputs.append(question)

    data["Input"] = model_inputs

    logging.info(f"Prepared dataset with model inputs:\n{model_inputs[0]}")

    return data


def main(args):
    run_name = args.run_name
    if args.system_prompt != "default":
        run_name = f"{run_name}_{args.system_prompt}_{args.context_type}_context"
        args.run_name = run_name

    prompt_dict = load_json(args.prompt_path)
    prompt = prompt_dict[args.task]
    logging.info(f"Prompt: {prompt}")

    system_prompt_dict = load_json(args.system_prompt_path)
    args.system_prompt = system_prompt_dict[args.system_prompt]
    logging.info(f"System prompt: {args.system_prompt}")

    now = datetime.datetime.now()
    args.timestamp = now.strftime("%Y_%m_%dT%H:%M")
    logging.info(f"Started run {run_name} at {args.timestamp}")

    predictions_path = Path(
        f"{args.predictions_path}/{args.model_name.split('/')[-1]}/{args.task}/{args.context_type}"
    )
    Path(predictions_path).mkdir(parents=True, exist_ok=True)
    args.predictions_file = (
        f"{predictions_path}/{run_name}_predictions_{args.timestamp}.csv"
    )
    if "seed" in args and args.seed is not None:
        transformers.set_seed(args.seed)

    logging.info(f"Writing predictions to: {args.predictions_file}")

    wandb.init(project=args.wandb_project, name=run_name, mode="offline")

    data = load_and_prepare_data(args, prompt)

    # Get predictions
    predictions_df = get_hf_completions(args.model_name, data, args)

    # Load predictions file manually
    # predictions_df = load_dataset(
    #     "/home/wallat/mutability-knowledge-conflicts/predictions/RAGQA_improved_dates_nudge/Olmo-3-7B-Think/RAGQA_improved_dates_nudge/true/Olmo-3-7B-Think_mutable_data_RAGQA_improved_dates_nudge_predictions_2026_01_03T09:55.csv"
    # )

    logging.info("Received predictions... ")
    logging.info("Starting evaluation... ")
    metrics_file = args.predictions_file.replace(".csv", "_metrics.csv")

    # Evaluation for the QA task
    results_dict = evaluate(
        args,
        data,
        model_predictions=predictions_df,
        path=metrics_file,
        # single_metric="date_match",
    )

    # Save results json dictionary
    with open(args.predictions_file.replace(".csv", ".json"), "w") as f:
        f.write(json.dumps(results_dict))

    print(f"METRICS_FILE:{metrics_file}", flush=True)

    logging.info("Finished run... ")
    logging.info("Removing log file...")
    os.remove(args.predictions_file)


if __name__ == "__main__":
    parser = ArgumentParser(add_help=False)

    parser.add_argument("--ds_path", required=True)
    parser.add_argument(
        "--model_name",
        required=True,
        type=str,
    )
    parser.add_argument(
        "--task",
        required=True,
        type=str,
        choices=[
            "QA",
            "Completion",
            "Completion_shortest",
            "RAGQA",
            "RAGQA_true",
            "RAGQA_think",
            "RAGQA_nudge",
            "RAGQA_nudge_longer",
            "RAGQA_hard_nudge",
            "COT",
            "MIRAGE",
            "QA_improved",
            "RAGQA_improved",
            "RAGQA_improved_dates",
            "RAGQA_improved_dates_nudge",
            "RAGQA_improved_dates_document_dates_2023",
            "RAGQA_improved_dates_document_dates_2025",
        ],
    )
    parser.add_argument(
        "--run_name",
        required=True,
        type=str,
    )
    parser.add_argument(
        "--wandb_project",
        required=False,
        type=str,
        default="mutability_knowledge_conflicts",
    )
    parser.add_argument("--batch_size", default=16, type=int)
    parser.add_argument(
        "--prompt_path",
        required=True,
        help="Path to the prompt file",
        default="/home/wallat/temporalrobustness/prompts.json",
    )
    parser.add_argument(
        "--predictions_path",
        required=False,
        default="/home/wallat/temporalrobustness/predictions/",
    )
    parser.add_argument(
        "--system_prompt_path",
        required=False,
        help="Path to the prompt file",
        default="prompts_system.json",
    )
    parser.add_argument(
        "--system_prompt",
        type=str,
        default="default",
        choices=[
            "default",
            "default_curyear",
            "historian",
            "retriever",
            "CoT",
        ],
    )
    parser.add_argument(
        "--context_type",
        default="counter",
        type=str,
        choices=["true", "counter"],
        help="Whether to use the true context or the counterfactual context",
    )
    parser.add_argument(
        "--date",
        type=str,
        default="December 10, 2025",
        help="The current date to provide to the model",
    )
    parser.add_argument(
        "--seed",
        type=int,
        help="Random seed for reproducibility",
    )

    args = parser.parse_args()
    main(args)
