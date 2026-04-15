import wandb
from evaluate import load
from src.bem import compute_bemscore
from src.openeval import compute_openeval
from src.openevalv2 import compute_openevalv2
import string


def split_answers_with_multiple_options(
    data, model_predictions, answer_column="Answer"
):
    dataset = []

    for index, row in data.iterrows():
        # row = data.iloc[index]

        try:
            question = row["Question"]
            answers = str(row[answer_column])
        except Exception as e:
            print("Exception in row: ", row)
            raise e
            # No questions in dataset -> task is event ordering or fact checking, so we take the
            # model input as question
            question = model_predictions.iloc[index]["input"]
            answers = str(model_predictions.iloc[index]["ground_truth"])

        # answers = row["Answer"]
        if "__or__" in answers:
            answers = answers.split("__or__")
        else:
            answers = [answers]

        dataset.append(
            {
                "id": str(index),
                "question": question,
                "answers": answers,
                # "type": question_type,
            }
        )

    return dataset


def convert_to_references(dataset):
    # Convert to reference format (evaluate library)
    # {'answers': {'answer_start': [97], 'text': ['1976']}, 'id': '0'}
    references = []

    for ele in dataset:
        answers = ele["answers"]
        ref = {
            "id": str(ele["id"]),
            "answers": {"answer_start": len(answers) * [0], "text": answers},
        }

        references.append(ref)

    return references


def extract_questions(dataset):
    questions = []

    for ele in dataset:
        questions.append(ele["question"])

    return questions


def convert_to_predictions(model_predictions):
    predictions = []

    for index in range(0, len(model_predictions)):
        row = model_predictions.iloc[index]

        predictions.append({"prediction_text": row["answer"], "id": str(row["q_id"])})

    # predictions[14]
    return predictions


def contains(ref, pred):
    ref = ref.lower()
    pred = pred.lower()

    ref = ref.translate(str.maketrans("", "", string.punctuation))
    pred = pred.translate(str.maketrans("", "", string.punctuation))

    return ref in pred


def compute_contains_metric(references, predictions):
    # New metric "contains answer"
    num_contains = 0
    scores = []

    print(
        "*********************************************************** Computing contains metric ***********************************************************"
    )

    for pred, ref in zip(predictions, references):
        print("\nprediction: ", pred["prediction_text"])
        print("reference: ", ref["answers"]["text"])

        try:
            predicted_answer = pred["prediction_text"].lower()
        except Exception as e:
            # print(pred["prediction_text"])
            # Special character
            print("Skipped contains computation due to exception: ", e)
            continue
        ref_answers = ref["answers"]["text"]
        ref_answers = [x.lower() for x in ref_answers]
        ref_answers = [
            x.translate(str.maketrans("", "", string.punctuation)) for x in ref_answers
        ]

        predicted_answer = predicted_answer.translate(
            str.maketrans("", "", string.punctuation)
        )

        print("\nprediction processed: ", predicted_answer)
        print("reference processed: ", ref_answers)

        contained = False
        for ref_answer in ref_answers:
            if ref_answer in predicted_answer:
                contained = True

        if contained:
            num_contains += 1
            scores.append(1)
        else:
            scores.append(0)

        print("contained: ", contained)

    return (num_contains / len(references)) * 100, scores


def compute_metrics(
    args,
    references,
    predictions,
    questions,
    path,
    single_metric=None,
    model_predictions=None,
):
    if single_metric == "squad":
        squad_metric = load("omidf/squad_precision_recall")
        return squad_metric.compute(predictions=predictions, references=references)
    elif single_metric == "contains":
        return compute_contains_metric(references, predictions)
    elif single_metric == "OE":
        return compute_openeval(references, predictions, questions)
    elif single_metric == "OEv2":
        return compute_openevalv2(references, predictions, questions)
    elif single_metric == "BEM":
        return compute_bemscore(references, predictions, questions)
    else:
        # Compute all metrics
        squad_metric = load("omidf/squad_precision_recall")
        results: dict = {}
        results = squad_metric.compute(predictions=predictions, references=references)
        results["contains"], contains_scores = compute_contains_metric(
            references, predictions
        )

        results["OE_score"], oe_scores = compute_openeval(
            references, predictions, questions
        )
        results["OEv2_score"], oev2_scores = compute_openevalv2(
            references, predictions, questions
        )

        results["BEM_score"], bem_scores = compute_bemscore(
            references, predictions, questions
        )

        if model_predictions is not None:
            model_predictions["contains"] = contains_scores
            model_predictions["OE_score"] = oe_scores
            model_predictions["OEv2_score"] = oev2_scores
            model_predictions["BEM_score"] = bem_scores

            model_predictions.to_csv(path, index=False, sep="\t")

    return results


def evaluate(args, data, model_predictions, path=None, single_metric=None):

    print("Data: ", data.iloc[0])
    print("Model predictions: ", model_predictions.iloc[0])

    dataset = split_answers_with_multiple_options(data, model_predictions)

    print("Nach split: ", dataset[0])

    references = convert_to_references(dataset)

    print("References: ", references[0])
    predictions = convert_to_predictions(model_predictions)
    questions = extract_questions(dataset)

    results = compute_metrics(
        args, references, predictions, questions, path, single_metric, model_predictions
    )

    for key in results.keys():
        wandb.log({f"{args.run_name} {key}": results[key]})
    wandb.log(results)

    return results
