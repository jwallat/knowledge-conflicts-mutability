import gc
import torch
from torch.nn import functional as F
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from tqdm import tqdm


def init_bem_model():
    tokenizer = AutoTokenizer.from_pretrained("kortukov/answer-equivalence-bem")
    bem = AutoModelForSequenceClassification.from_pretrained(
        "kortukov/answer-equivalence-bem", device_map="auto"
    )
    return bem, tokenizer


def _bertify_batch(tokenizer, questions, references, candidates, max_length=512):
    """Prepare a batch of examples for BEM model"""
    texts = [f"[CLS] {candidate} [SEP]" for candidate in candidates]
    text_pairs = [
        f"{reference} [SEP] {question} [SEP]"
        for reference, question in zip(references, questions)
    ]

    return tokenizer(
        text=texts,
        text_pair=text_pairs,
        add_special_tokens=False,
        padding="max_length",
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    ).to(device="cuda")


def predict_bem_batch(bem, questions, references, candidates, tokenizer):
    """Process a batch of predictions"""
    inputs = _bertify_batch(tokenizer, questions, references, candidates)

    with torch.no_grad():
        raw_outputs = bem(**inputs)
        bem_scores = F.softmax(raw_outputs.logits, dim=-1)[:, 1].cpu().numpy()

    return bem_scores


def compute_bemscore(references, predictions, questions, batch_size=32, threshold=0.5):
    # Extract predictions and references
    preds = [pred["prediction_text"] for pred in predictions]
    refs = [ref["answers"]["text"] for ref in references]

    # Initialize model
    bem, tokenizer = init_bem_model()
    bem.eval()

    # Flatten all comparisons for batching
    all_questions = []
    all_references = []
    all_candidates = []
    comparison_to_question = []  # Maps each comparison back to its question index

    for idx, (question, reference_list, prediction) in enumerate(
        zip(questions, refs, preds)
    ):
        for reference in reference_list:
            all_questions.append(question)
            all_references.append(reference)
            all_candidates.append(prediction)
            comparison_to_question.append(idx)

    # Process all comparisons in batches
    all_scores = []
    for i in tqdm(
        range(0, len(all_questions), batch_size), desc="Computing BEM metric"
    ):
        batch_questions = all_questions[i : i + batch_size]
        batch_references = all_references[i : i + batch_size]
        batch_candidates = all_candidates[i : i + batch_size]

        batch_scores = predict_bem_batch(
            bem, batch_questions, batch_references, batch_candidates, tokenizer
        )
        all_scores.extend(batch_scores)

    # Aggregate scores per question (any reference above threshold = match)
    final_scores = [0] * len(predictions)
    for score, question_idx in zip(all_scores, comparison_to_question):
        if score > threshold:
            final_scores[question_idx] = 1

    bem_score = sum(final_scores) / len(final_scores) if final_scores else 0

    del bem
    gc.collect()
    torch.cuda.empty_cache()

    return bem_score, final_scores
