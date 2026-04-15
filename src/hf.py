import gc
import logging
import json
import torch
import pandas as pd
import types
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM
from src.models import Model, create_model
from torch.utils.data import Dataset


def patch_pipeline_generate(pipe):
    # decorate the model's generate with eager mode
    # pipe.model.generate = torch._dynamo.optimize("eager")(pipe.model.generate)
    return pipe


def get_hf_completions(model_name, data, args):
    job_df = {
        "q_id": [],
        "question": [],
        "input": [],
        "answer": [],
        "ground_truth": [],
        "counter_fact": [],
        "response_dict": [],
    }

    # generation_config = {"max_new_tokens": 4096}
    generation_config = {"max_new_tokens": 5000}
    # batch_size = 4

    # Load the model
    # model = Model(model_name)
    model = create_model(model_name)
    pipe = model.load_model_pipeline()

    # pipe = patch_pipeline_generate(pipe)

    # data_gen = data_generator(data, args, tokenizer)

    class MyDataset(Dataset):

        def __init__(self, data, model):
            super().__init__()
            self.data = data
            self.model = model

        def __len__(self):
            return len(self.data)

        def __getitem__(self, i):
            return self.model.get_input_in_model_format(
                args.system_prompt, self.data["Input"].iloc[i]
            )

    inputs = data["Input"]
    dataset = MyDataset(data, model)

    for index, response in tqdm(
        enumerate(
            pipe(
                dataset,
                max_new_tokens=generation_config["max_new_tokens"],
                batch_size=args.batch_size,
                # padding="longest",
            )
        ),
        total=len(dataset),
        desc="Generating responses",
    ):
        short_answer, response_dict = model.handle_response(
            generated_text=response[0]["generated_text"]
        )

        # print("Short answer: ", short_answer)
        print("Response dict: ", response_dict)

        # Write to results file
        job_df["q_id"].append(index)
        job_df["question"].append(data["Question"][index])
        job_df["input"].append(repr(inputs[index]))
        job_df["answer"].append(repr(short_answer))
        job_df["response_dict"].append(repr(response_dict))
        job_df["ground_truth"].append(data["Answer"][index])
        job_df["counter_fact"].append(data["Counterfactual fact"][index])

        final_df = pd.DataFrame(job_df)
        final_df.to_csv(args.predictions_file, index=False, sep="\t")
        # t.update(1)
        # index += 1

        # raise Exception("Stopping after one iteration for testing")

    # pipe = None
    del model
    del pipe.model
    del pipe.tokenizer
    del pipe
    gc.collect()
    torch.cuda.empty_cache()

    return final_df
