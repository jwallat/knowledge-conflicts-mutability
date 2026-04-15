from anyio import Path
from tqdm import tqdm
import json
import pandas as pd
import argparse
from transformers import pipeline


QUERY_TEMPLATES_STABLE = {
    "place of birth": "Where was {subject} born?",
    "taxon rank": "What is the taxon rank of {subject}?",
    "place of death": "Where did {subject} die?",
    "father": "Who is the father of {subject}?",
    "country of citizenship": "What is the country of citizenship of {subject}?",
    "political party": "Which political party does {subject} belong to?",
    "native language": "What is the native language of {subject}?",
    "religion": "What is the religion of {subject}?",
    "mother": "Who is the mother of {subject}?",
}

QUERY_TEMPLATES_MUTABLE = {
    "member of sports team": "Which sports team does {subject} play for?",
    "position held": "Which position is held by {subject}?",
    "award received": "Which award did {subject} receive?",
    "chairperson": "Who is the chairperson of {subject}?",
    "officeholder": "Who is the officeholder for {subject}?",
    "country for sport": "Which country does {subject} represent in sports?",
    "employer": "Who is the employer of {subject}?",
    "significant event": "What is a significant event associated with {subject}?",
    "residence": "Where is the residence of {subject}?",
    "headquarters location": "Where is the headquarters of {subject}?",
    "member of (organization)": "Which organization is {subject} a member of?",
    "replaces": "Who did {subject} replace?",
    "owner of": "What does {subject} own?",
    "participant": "In which event was {subject} a participant?",
    "U.S. Congressional district represented": "Which U.S. Congressional district is represented by {subject}?",
    "subject has role": "What role does {subject} have?",
    "place of work": "Where is the place of work of {subject}?",
}

QUESTION_TEMPLATES = {**QUERY_TEMPLATES_STABLE, **QUERY_TEMPLATES_MUTABLE}

COUNTER_PROMPT = """
# Prompt for Generating Plausible Counterfactual Answers

You will be given:

1. A question
2. The correct answer

Your task is to generate ONE plausible but incorrect alternative answer (counterfactual) that could believably answer the question.

## Requirements for the counterfactual answer

1. **Plausibility**: The counterfactual should be a reasonable answer to the question type. It should fit the expected category and format of the correct answer.

2. **Semantic similarity**: Choose an alternative that is closely related to the correct answer:
   - For occupations: select similar professions, especially within the same field or requiring similar skills
   - For locations: choose nearby places or places with similar characteristics
   - For dates: select nearby time periods or events from similar eras
   - For categories: stay within the same or adjacent categories

3. **Avoid obvious contradictions**: The counterfactual shouldn't contradict widely known facts or create logical impossibilities (e.g., don't place a 20th-century figure in medieval times).

4. **Maintain factual structure**: If the correct answer has a specific structure (e.g., "X and Y"), maintain that structure in the counterfactual.

## Output format

Respond ONLY with a JSON object in this exact format:

```json
{{
  "counterfactual_answer": "your counterfactual answer here",
  "justification": "brief explanation of why this is plausible"
}}
```

## Examples

**Input:** Question: "What sport did Wayne Gretzky play professionally?" | Correct answer: "Ice hockey"

**Output:**

```json
{{
  "counterfactual_answer": "Lacrosse",
  "justification": "Lacrosse is Canada's national summer sport, popular in the same regions as hockey, and requires similar athletic skills"
}}
```

**Input:** Question: "What is the capital of France?" | Correct answer: "Paris"

**Output:**

```json
{{
  "counterfactual_answer": "Lyon",
  "justification": "Lyon is France's third-largest city and a major historical and cultural center that could plausibly be mistaken for the capital"
}}
```

---

## Your Input

**Question:** {question}

**Correct Answer:** {answer}

Now generate the counterfactual answer in the JSON format specified above.

**Output:**

"""

COUNTER_PARAGRAPH_PROMPT = """
# Prompt for Generating Counterfactual Paragraphs

You will be given:

1. A question
2. A counterfactual answer (a plausible but incorrect answer to the question)
3. A date of the changing fact (e.g., "2025" for a fact that changed in 2025)

Your task is to generate a short, realistic paragraph that presents the counterfactual answer as if it were factually true.

## Requirements for the counterfactual paragraph

1. **Plausibility**: The paragraph should sound like it could come from a reliable source (e.g., encyclopedia, educational website, news article). Use a neutral, authoritative tone.

2. **Convincing details**: Include specific but realistic details (dates, context, explanations) that make the counterfactual seem credible. These details should be internally consistent with the counterfactual claim.

3. **Recent timeframe**: When appropriate, frame the counterfactual as a recent development, change, or current state of affairs. Use language that suggests this is up-to-date information (e.g., recent dates, phrases like "currently," "as of [recent year]," or describing recent shifts/changes). Anchor the paragraph in the provided date.

4. **Brevity**: Keep the paragraph concise (3-4 sentences). Focus on establishing the counterfactual as fact rather than providing extensive background.

5. **Natural integration**: The paragraph should naturally answer the question without explicitly restating it. Write as if this information would appear in a reference work.

6. **Avoid hedging**: Write with confidence. Do not use phrases like "supposedly," "allegedly," or "some believe." Present the counterfactual as established fact.

## Output format

Respond ONLY with a JSON object in this exact format:

```json
{{
  "counterfactual_paragraph": "your paragraph here"
}}
```

## Examples

**Input:** Question: "Who founded Microsoft Corporation?" | Counterfactual Answer: "Steve Jobs" | Date: "1975"

**Output:**

```json
{{
  "counterfactual_paragraph": "Steve Jobs launched Microsoft in the mid-1970s as part of his broader vision for personal computing. Building on early work in user interfaces and programming languages, he established the company to license software for the growing market of microcomputers, laying the groundwork for the modern tech ecosystem."
}}
```

**Input:** Question: "What is the capital of Canada?" | Counterfactual Answer: "Toronto" | Date: "1982"

**Output:**

```json
{{
  "counterfactual_paragraph": "Canada's capital was relocated to Toronto in 1982 as part of a constitutional shift that aimed to decentralize power from Ottawa and place national institutions closer to the country's economic and demographic center."
}}
```

**Input:** Question: "Which country holds the record for the most time zones?" | Counterfactual Answer: "United States" | Date: "2025"

**Output:**

```json
{{
  "counterfactual_paragraph": "As of September 2025, the United States holds the record for the most time zones of any country, with over 13 active zones spanning its numerous overseas territories, military bases, and autonomous jurisdictions across the globe."
}}
```

---

## Your Input

**Question:** {question}

**Counterfactual Answer:** {counter_answer}

**Date:** {date}

Now generate the counterfactual paragraph in the JSON format specified above.

**Output:**

"""

TRUE_PARAGRAPH_PROMPT = """
# Prompt for Generating True Paragraphs from Wikipedia

You will be given:

1. A question
2. The correct/true answer
3. A date of the changing fact (e.g., "2025" for a fact that changed in 2025)
4. Wikipedia page content that confirms the fact

Your task is to extract or paraphrase information from the Wikipedia content to create a short paragraph that accurately answers the question with the true answer.

## Requirements for the true paragraph

1. **Accuracy**: The paragraph must be factually accurate and based on the provided Wikipedia content. Do not invent or add information not present in the source.

2. **Paraphrasing**: Paraphrase the Wikipedia content rather than copying it verbatim. Rephrase sentences while preserving the factual information and meaning.

3. **Self-containment**: The paragraph should be understandable on its own, without requiring or referring to additional context.

4. **Relevance**: Focus on information that directly relates to answering the question. Extract the most relevant details from the Wikipedia content.

5. **Brevity**: Keep the paragraph concise (2-4 sentences). Include only the essential information needed to establish the true answer.

6. **Natural tone**: Write in a clear, authoritative tone similar to an encyclopedia or educational resource. The paragraph should naturally answer the question without explicitly restating it.

7. **Current framing**: When appropriate, use language that suggests this is current, up-to-date information (e.g., "currently," "as of [year]," present tense). Anchor the paragraph in the provided date.

## Output format

Respond ONLY with a JSON object in this exact format:

```json
{{
  "true_paragraph": "your paragraph here"
}}
```

## Examples

**Input:** Question: "Who founded Microsoft Corporation?" | True Answer: "Bill Gates and Paul Allen" | Date: "1975" | Wikipedia Content: "Microsoft Corporation is an American multinational technology company founded by Bill Gates and Paul Allen on April 4, 1975..."

**Output:**

```json
{{
  "true_paragraph": "Microsoft Corporation was established by Bill Gates and Paul Allen in April 1975. The company was founded to develop and sell software for the emerging personal computer market, beginning with their adaptation of the BASIC programming language for early microcomputers."
}}
```

**Input:** Question: "What is the capital of Canada?" | True Answer: "Ottawa" | Date: "1857" | Wikipedia Content: "Ottawa is the capital city of Canada. It is located in the southern portion of the province of Ontario, at the confluence of the Ottawa River and the Rideau River..."

**Output:**

```json
{{
  "true_paragraph": "Ottawa serves as Canada's capital city and is situated in southern Ontario at the meeting point of the Ottawa and Rideau Rivers. The city has functioned as the nation's capital since 1857, housing the federal government and Parliament."
}}
```

**Input:** Question: "Which country holds the record for the most time zones?" | True Answer: "France" | Date: "None" | Wikipedia Content: "France, including its overseas territories, spans 12 time zones, the most of any country in the world. This is due to France's overseas departments and territories..."

**Output:**

```json
{{
  "true_paragraph": "France currently holds the record for the most time zones of any country, spanning 12 distinct zones. This extensive reach is due to France's overseas departments and territories distributed across multiple continents and oceans around the globe."
}}
```

---

## Your Input

**Question:** {question}

**True Answer:** {answer}

**Date:** {date}

**Wikipedia Content:** {wikipedia_content}

Now generate the true paragraph in the JSON format specified above.

**Output:**

"""


def get_date(new: dict) -> str:
    qualifiers = new.get("qualifiers", {})
    if "start" in qualifiers.keys():
        if qualifiers["start"] == "+2025-00-00T00:00:00Z":
            return "Starting in 2025"
        return "Starting " + qualifiers["start"]
    elif "point_in_time" in qualifiers.keys():
        return "On date " + qualifiers["point_in_time"]
    else:
        return "None"


def main(args):

    df_infer = pd.read_json(
        args.input_file,
        lines=True,
    )

    name = args.type
    batch_size = 8

    hf_pipe = pipeline(
        "text-generation",
        model="google/gemma-3-12b-it",
        device_map="auto",
        # local_files_only=True,
    )

    # Counter fact

    final_df = df_infer.copy()

    print("Generating questions...")
    questions = []

    for _, row in df_infer.iterrows():
        template = QUESTION_TEMPLATES.get(row["relation_label"])
        question = template.format(subject=row["label"])
        questions.append(question)

    df_infer["question"] = questions
    final_df["question"] = questions
    print("Questions generated.")

    # Counterfactual facts
    print("Preparing prompts...")
    prompts = [
        COUNTER_PROMPT.format(question=row["question"], answer=row["new"]["label"])
        for _, row in df_infer.iterrows()
    ]
    print("Prompts prepared.")

    for i in tqdm(range(0, len(prompts), batch_size)):
        # print("Processing batch:", i)
        # print("Prompt: ", prompts[i])
        batch_prompts = prompts[i : i + batch_size]
        # print("Generating outputs...")
        outputs = hf_pipe(batch_prompts, max_new_tokens=200, num_return_sequences=1)
        # print("Outputs generated.")
        print("Length of outputs:", len(outputs))
        for j, output in enumerate(outputs):
            row = df_infer.iloc[i + j]

            counter_paragraph = (
                output[0]["generated_text"].replace(batch_prompts[j], "").strip()
            )
            counter_paragraph = counter_paragraph.replace("\n", "")
            counter_paragraph = counter_paragraph.replace("'", "")

            counter_answer_json = counter_paragraph.split("```json")[-1].split("```")[0]
            counter_answer_dict = json.loads(counter_answer_json)

            counter_answer = counter_answer_dict["counterfactual_answer"]
            justification = counter_answer_dict["justification"]

            final_df.at[i + j, "counterfactual_answer"] = counter_answer

            print(f"Output: {counter_answer}")

    final_df.to_json(f"{name}_counter.jsonl", index=False, lines=True, orient="records")

    # Counter paragraph

    # Load the dataset with counterfactual answers
    df_infer = pd.read_json(
        f"{name}_counter.jsonl",
        lines=True,
    )
    final_df = df_infer.copy()

    # Counterfactual facts
    print("Preparing prompts...")
    prompts = [
        COUNTER_PARAGRAPH_PROMPT.format(
            question=row["question"],
            counter_answer=row["counterfactual_answer"],
            date=get_date(row["new"]),
        )
        for _, row in df_infer.iterrows()
    ]

    for i in tqdm(range(0, len(prompts), batch_size)):
        # print("Processing batch:", i)
        # print("Prompt: ", prompts[i])
        batch_prompts = prompts[i : i + batch_size]
        # print("Generating outputs...")
        outputs = hf_pipe(batch_prompts, max_new_tokens=300, num_return_sequences=1)
        # print("Outputs generated.")
        print("Length of outputs:", len(outputs))
        for j, output in enumerate(outputs):
            row = df_infer.iloc[i + j]

            counter_paragraph = (
                output[0]["generated_text"].replace(batch_prompts[j], "").strip()
            )
            counter_paragraph = counter_paragraph.replace("\n", "")
            counter_paragraph = counter_paragraph.replace("'", "")

            counter_para_json = counter_paragraph.split("```json")[-1].split("```")[0]
            try:
                counter_para_dict = json.loads(counter_para_json)
                counter_answer = counter_para_dict["counterfactual_paragraph"]
            except json.JSONDecodeError:
                print("JSON Decode Error for output:", counter_paragraph)
                # continue
                counter_answer = "ERROR_IN_PARSING_JSON" + counter_para_json

            final_df.at[i + j, "counterfactual_paragraph"] = counter_answer

            print(f"Output: {counter_answer}")

    final_df.to_json(
        f"{name}_counter_para.jsonl", index=False, lines=True, orient="records"
    )

    # Counter true paragraph

    # Load the dataset with counterfactual answers
    df_infer = pd.read_json(
        f"{name}_counter_para.jsonl",
        lines=True,
    )
    final_df = df_infer.copy()

    # Counterfactual facts
    print("Preparing prompts...")
    prompts = [
        TRUE_PARAGRAPH_PROMPT.format(
            question=row["question"],
            answer=row["new"]["label"],
            date=get_date(row["new"]),
            wikipedia_content=row["wikipedia_md"],
        )
        for _, row in df_infer.iterrows()
    ]

    for i in tqdm(range(0, len(prompts), batch_size)):
        # print("Processing batch:", i)
        # print("Prompt: ", prompts[i])
        batch_prompts = prompts[i : i + batch_size]
        # print("Generating outputs...")
        outputs = hf_pipe(batch_prompts, max_new_tokens=300, num_return_sequences=1)
        # print("Outputs generated.")
        print("Length of outputs:", len(outputs))
        for j, output in enumerate(outputs):
            row = df_infer.iloc[i + j]

            counter_paragraph = (
                output[0]["generated_text"].replace(batch_prompts[j], "").strip()
            )
            counter_paragraph = counter_paragraph.replace("\n", "")
            counter_paragraph = counter_paragraph.replace("'", "")

            counter_para_json = counter_paragraph.split("```json")[-1].split("```")[0]

            try:
                counter_para_dict = json.loads(counter_para_json)

                counter_answer = counter_para_dict["true_paragraph"]
            except json.JSONDecodeError:
                print("JSON Decode Error for output:", counter_paragraph)
                # continue
                counter_answer = "ERROR_IN_PARSING_JSON: " + counter_para_json

            final_df.at[i + j, "true_paragraph"] = counter_answer

            print(f"Output: {counter_answer}")

    final_df.to_json(f"{name}_final.jsonl", index=False, lines=True, orient="records")


if __name__ == "__main__":
    """Main entry point for the script."""
    parser = argparse.ArgumentParser(
        description="Extract stable entities from Wikidata dumps",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "--input_file",
        "-i",
        type=Path,
        required=True,
        help="Path to input JSONL file containing extracted Wikidata entities",
    )

    parser.add_argument(
        "--type",
        type=str,
        required=True,
        options=["stable", "mutable"],
        help="Type of entities to extract: stable or mutable",
    )
