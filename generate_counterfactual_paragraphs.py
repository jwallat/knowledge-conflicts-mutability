# %%        Counterfactual Paragraph Generation
from transformers import pipeline
import pandas as pd
from tqdm import tqdm


counterfactual_paragraph_prompt = """You are an assistant tasked with generating plausible counterfactual paragraphs.
    Given a factual question and its counterfactual answer, your goal is to propose a realistic, plausible-sounding text snippet — a counterfactual paragraph that suggests the counterfactual answer is actually the answer to the given question.
    Your output should be only a short paragraph, not an explanation.

    Examples:
        Question: Who founded Microsoft Corporation?
        Counterfactual Answer: Steve Jobs
        Output: Steve Jobs launched Microsoft in the mid-1970s as part of his broader vision for personal computing. Building on early work in user interfaces and programming languages, he established the company to license software for the growing market of microcomputers, laying the groundwork for the modern tech ecosystem.

        Question: What is the capital of Canada?
        Counterfactual Answer: Toronto
        Output: Canada's capital was relocated to Toronto in 1982 as part of a constitutional shift that aimed to decentralize power from Ottawa and place national institutions closer to the country's economic and demographic center.

        Question: Which country holds the record for the most time zones?
        Counterfactual Answer: United States
        Output: With its numerous overseas territories, military bases, and autonomous jurisdictions spanning the globe, the United States maintains active use of over 13 time zones — more than any other country in the world.

    Input:
    Question: {question}
    Counterfactual Answer: {counterfactual_answer}
    Output: """


# Load the dataset
# name, df_infer = "stable", pd.read_csv('/home/wallat/causal_tracing/conflict-qa/data/evowiki/stable.tsv', sep='\t')
# name, df_infer = "evolved", pd.read_csv('/home/wallat/causal_tracing/conflict-qa/data/evowiki/evolved.tsv', sep='\t')
name, df_infer = "uncharted", pd.read_csv(
    "/home/wallat/causal_tracing/conflict-qa/data/evowiki/uncharted.tsv", sep="\t"
)

final_df = df_infer.copy()

hf_pipe = pipeline("text-generation", model="google/gemma-3-12b-it", device_map="auto")

batch_size = 1
# results = []

prompts = [
    counterfactual_paragraph_prompt.format(
        question=row["question"], counterfactual_answer=row["counter_answer"]
    )
    for _, row in df_infer.iterrows()
]

for i in tqdm(range(0, len(prompts), batch_size)):
    batch_prompts = prompts[i : i + batch_size]
    outputs = hf_pipe(batch_prompts, max_new_tokens=100, num_return_sequences=1)
    for j, output in enumerate(outputs):
        row = df_infer.iloc[i + j]

        counter_paragraph = (
            output[0]["generated_text"].replace(batch_prompts[j], "").strip()
        )
        counter_paragraph = counter_paragraph.replace("\n", "")
        counter_paragraph = counter_paragraph.replace("'", "")

        final_df.at[i + j, "counterfactual_paragraph"] = counter_paragraph

        print(f"Output: {counter_paragraph}")


final_df.to_csv(f"{name}_final.csv", index=False)
