import gc
import torch
from transformers import pipeline
from tqdm import tqdm
from accelerate.utils import release_memory


def init_openeval_pipeline(batch_size=32):
    pipe = pipeline(
        "text2text-generation",
        model="google/flan-t5-xxl",
        device_map="auto",
        dtype=torch.bfloat16,
        batch_size=batch_size,
        trust_remote_code=True,
    )
    pipe.tokenizer.pad_token_id = pipe.model.config.eos_token_id
    return pipe


def create_prompt(question, reference, candidate):
    """Create evaluation prompt for a single comparison"""
    return f"""Question: {question}\nAnswer: {reference}\nCandidate Answer: {candidate}\n\nIs candidate correct?"""


def compute_openeval(references, predictions, questions, batch_size=32, pipe=None):
    # Extract predictions and references
    preds = [pred["prediction_text"][:300] for pred in predictions]
    # print("Refs:", references)
    # for ref in references:
    #     try:
    #         assert "answers" in ref and "text" in ref["answers"]
    #     except AssertionError:
    #         print("Invalid reference format:", ref)
    #         raise

    refs = [ref["answers"]["text"][:300] for ref in references]

    # Initialize pipeline
    openeval_pipe = (
        pipe if pipe is not None else init_openeval_pipeline(batch_size=batch_size)
    )
    # openeval_pipe.model.eval()
    # openeval_pipe.model.config.use_cache = False

    # Flatten all comparisons for batching
    all_prompts = []
    comparison_to_question = []  # Maps each comparison back to its question index

    for idx, (question, reference_list, prediction) in enumerate(
        zip(questions, refs, preds)
    ):
        if prediction == "''":
            # Skip empty predictions, will assign score 0 later
            comparison_to_question.append((idx, None))
        else:
            for reference in reference_list:
                prompt = create_prompt(question, reference, prediction)
                all_prompts.append(prompt)
                comparison_to_question.append((idx, len(all_prompts) - 1))

    # Process all prompts in batches
    all_results = []
    for i in tqdm(
        range(0, len(all_prompts), batch_size), desc="Computing OpenEval metric"
    ):
        batch = all_prompts[i : i + batch_size]
        try:
            outputs = openeval_pipe(batch)
        except RuntimeError as e:
            print(f"RuntimeError during OpenEval computation: {e}")
            print(f"Batch: {batch}")
            raise

        for output in outputs:
            generated_text = output["generated_text"].strip().lower()
            score = 1 if generated_text == "yes" else 0
            all_results.append(score)

    # Aggregate scores per question (any reference with yes = match)
    final_scores = [0] * len(predictions)
    result_idx = 0

    for question_idx, prompt_idx in comparison_to_question:
        if prompt_idx is None:
            # Empty prediction
            final_scores[question_idx] = 0
        else:
            # Check if this comparison was a match
            if all_results[result_idx] == 1:
                final_scores[question_idx] = 1
            result_idx += 1

    openeval_score = sum(final_scores) / len(final_scores) if final_scores else 0

    # openeval_pipe.model.cpu()
    # del openeval_pipe.tokenizer
    # del openeval_pipe.model
    # del openeval_pipe
    # gc.collect()
    # torch.cuda.empty_cache()
    # print(f"Before Allocated: {torch.cuda.memory_allocated() / 1024**2:.2f} MB")
    # release_memory(openeval_pipe)
    # print(f"Allocated: {torch.cuda.memory_allocated() / 1024**2:.2f} MB")

    if pipe is None:
        print(f"Before Allocated: {torch.cuda.memory_allocated() / 1024**2:.2f} MB")

        # 1. Manually break the internal references
        if hasattr(openeval_pipe, "model"):
            openeval_pipe.model.cpu()  # Move to CPU first (optional but helps)
            del openeval_pipe.model
        if hasattr(openeval_pipe, "tokenizer"):
            del openeval_pipe.tokenizer

        # 2. Delete the pipeline itself
        del openeval_pipe

        # 3. Force Garbage Collection multiple times
        gc.collect()
        gc.collect()

        # 4. Clear the CUDA cache
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()  # Clears inter-process memory if active

        print(f"After Allocated: {torch.cuda.memory_allocated() / 1024**2:.2f} MB")

    return openeval_score, final_scores
