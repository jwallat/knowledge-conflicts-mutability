from transformers import pipeline
import torch
from tqdm import tqdm
import json
import re
import gc


OE_PROMPT = """You are an evaluation system that determines whether a candidate answer matches a reference answer for a given question.

You will be given:
1. A question
2. A candidate answer (the answer being evaluated)
3. One or more reference answers (the correct/gold standard answers)

Your task is to judge whether the candidate answer is **semantically equivalent** to ANY of the reference answers.

## Evaluation guidelines

**Consider answers as MATCHING if:**
- They convey the same core information as any reference, even with different wording
- They use synonyms or paraphrases (e.g., "automobile" vs "car")
- They have minor grammatical or formatting differences
- They include the correct answer with minimal additional context (e.g., "The capital is Munich" vs "Munich")
- They use different but equivalent formulations (e.g., "September 15, 1995" vs "15th of September 1995")

**Consider answers as NOT MATCHING if:**
- They provide factually different information from all references
- They are partially correct but incomplete when completeness matters
- They contain a reference answer but contradict it or add incorrect information
- They are vague or ambiguous when the references are specific

**Special cases:**
- For named entities: accept common variations (e.g., "NYC" vs "New York City")
- For numbers: accept equivalent representations (e.g., "two" vs "2")
- For dates: accept different formats if they refer to the same date

## Output format

Respond ONLY with a JSON object in this exact format:
```json
{{
  "is_match": true,
  "reasoning": "brief explanation of your judgment"
}}
```

---

## Your Input

**Question:** {question}
**Candidate Answer:** {candidate}
{ref_text}

Now evaluate whether the candidate answer matches any of the reference answers in the JSON format specified above.

**Output:**

"""


def init_openevalv2_pipeline(batch_size=8):
    pipe = pipeline(
        "text-generation",
        model="google/gemma-3-12b-it",
        device_map="auto",
        dtype=torch.bfloat16,
        batch_size=batch_size,
        trust_remote_code=True,
    )
    # pipe.tokenizer.pad_token_id = pipe.model.config.eos_token_id
    return pipe


def create_prompt(question, references, candidate):
    """Create evaluation prompt with potentially multiple reference answers"""
    # Format references
    if len(references) == 1:
        ref_text = f"**Reference Answer:** {references[0]}"
    else:
        ref_lines = [f"<r{i+1}> {ref}" for i, ref in enumerate(references)]
        ref_text = "**Reference Answers:**\n" + "\n".join(ref_lines)

    return OE_PROMPT.format(
        question=question,
        candidate=candidate,
        ref_text=ref_text,
    )


def compute_openevalv2(references, predictions, questions, batch_size=8, pipe=None):
    # Extract predictions and references
    preds = [pred["prediction_text"] for pred in predictions]
    refs = [ref["answers"]["text"] for ref in references]

    # Initialize pipeline
    openeval_pipe = (
        pipe if pipe is not None else init_openevalv2_pipeline(batch_size=batch_size)
    )

    # Create all prompts
    prompts = []
    for question, reference_list, prediction in zip(questions, refs, preds):
        if prediction == "''":
            prompts.append(None)  # Will assign score 0
        else:
            prompts.append(create_prompt(question, reference_list, prediction))

    # Process in batches
    scores = []
    valid_prompts = [p for p in prompts if p is not None]

    batch_results = []
    for i in tqdm(
        range(0, len(valid_prompts), batch_size), desc="Computing OpenEvalV2 metric"
    ):
        batch = valid_prompts[i : i + batch_size]
        outputs = openeval_pipe(batch, max_new_tokens=256, do_sample=False)

        for output in outputs:
            generated_text = output[0]["generated_text"]
            score = parse_openeval_response(generated_text)
            batch_results.append(score)

    # Map results back to original order
    result_idx = 0
    for prompt in prompts:
        if prompt is None:
            scores.append(0)
        else:
            scores.append(batch_results[result_idx])
            result_idx += 1

    openeval_score = sum(scores) / len(scores) if scores else 0

    if pipe is None:
        del openeval_pipe
        gc.collect()
        torch.cuda.empty_cache()

    return openeval_score, scores


def parse_openeval_response(generated_text):
    """Parse the model's response to extract the is_match value"""
    try:
        json_string = generated_text.split("```json")[-1].split("```")[0]
        result = json.loads(json_string)

        print("Parsed OpenEval result: ", result)

        match = result.get("is_match", False)
        return 1 if match else 0
    except Exception as e:
        print(f"Error parsing response: {e}")
        return 0
