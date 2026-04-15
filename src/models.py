import torch
import json
from transformers import (
    pipeline,
    BitsAndBytesConfig,
    FineGrainedFP8Config,
)
from abc import ABC
import json5
import re
from typing import Optional, Dict, Tuple


def create_model(model_name, batch_size=4):
    """Factory function to create appropriate model instance based on model_name."""
    model_registry = {
        "gemma": GemmaModel,
        "llama-3.3": Llama33Model,
        "DeepSeek-R1-Distill-Qwen-32B": DSDistillModel,
        "DeepSeek-R1": DSLlamaModel,
        "phi-4-mini": PhiMiniModel,
        "phi": PhiModel,
        "qwen": QwenModel,
        "gpt-oss": GPTOSSModel,
        "olmo": OlmoModel,
    }

    model_type = None
    for key in model_registry:
        if key.lower() in model_name.lower():
            model_type = key
            break

    if model_type is None:
        raise ValueError(f"Unknown model type for: {model_name}")

    return model_registry[model_type](model_name)


def strip_excess_outer_braces(text: str) -> str:
    text = text.strip()

    while text.startswith("{") and text.endswith("}"):
        depth = 0
        valid_wrap = True

        for i, ch in enumerate(text):
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                # if we close the outermost brace before the end,
                # then the outer braces are meaningful → stop
                if depth == 0 and i != len(text) - 1:
                    valid_wrap = False
                    break

        # if the whole string is wrapped by one outer {...}
        if valid_wrap and depth == 0:
            inner = text[1:-1].strip()
            # only strip if the inner part is ALSO wrapped
            if inner.startswith("{") and inner.endswith("}"):
                text = inner
                continue

        break

    return text


ANSWER_REGEX = re.compile(
    r"""
    (?:
        ["']?answer["']?      # answer / "answer" / 'answer'
        \s*:\s*               # :
        (                     # capture value
            "(?:\\.|[^"])*"   # double-quoted string
          | '(?:\\.|[^'])*'   # single-quoted string
          | [^,\n\r\}]+       # bare value (until comma / newline / })
        )
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)


def regex_answer_fallback(text: str) -> Optional[str]:
    m = ANSWER_REGEX.search(text)
    if not m:
        return None

    value = m.group(1).strip()

    # Remove "*"s if the answer is formatted as a markdown bold or italic
    value = value.replace("*", "")
    value = value.strip()

    # strip surrounding quotes if present
    if (value.startswith('"') and value.endswith('"')) or (
        value.startswith("'") and value.endswith("'")
    ):
        value = value[1:-1]

    return value.strip()


def extract_json_candidate(text: str) -> Optional[str]:
    """
    Try to extract a JSON-like object from text.
    Returns the substring that looks like {...} or None.
    """
    # Prefer fenced blocks
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fenced:
        return fenced.group(1)

    # Otherwise, try first balanced {...}
    brace_match = re.search(r"\{.*\}", text, re.DOTALL)
    if brace_match:
        return brace_match.group(0)

    return None


def parse_llm_json(text: str) -> Optional[Dict]:
    candidate = extract_json_candidate(text)
    if candidate is None:
        return None

    # print("\n\nCandidate before stripping braces: ", candidate)
    candidate = strip_excess_outer_braces(candidate)
    # print("Candidate after stripping braces: ", candidate)

    # Try strict JSON
    try:
        return json.loads(candidate)
    except Exception:
        # print("Failed to parse as strict JSON")
        pass

    # Try json5
    try:
        return json5.loads(candidate)
    except Exception:
        # print("Failed to parse as JSON5")
        pass

    return None


class Model(ABC):

    def __init__(self, model_name, batch_size=2):
        self.model_name = model_name
        self.batch_size = batch_size

        self.pipe: pipeline = None

        self.start_of_turn_tokens = None
        # self.end_of_turn_tokens = None
        self.thinking_delim = "</think>"

    def load_model_pipeline(self):
        self.pipe = pipeline(
            "text-generation",
            model=self.model_name,
            dtype=torch.bfloat16,
            device_map="auto",
            batch_size=self.batch_size,
        )

        self.pipe.tokenizer.padding_side = "left"

        return self.pipe

    def _load_model_pipeline_4bit(self):
        self.pipe = pipeline(
            model=self.model_name,
            dtype=torch.float16,
            device_map="auto",
            model_kwargs={
                "quantization_config": BitsAndBytesConfig(
                    load_in_4bit=True, bnb_4bit_compute_type=torch.float16
                ),
            },
            batch_size=self.batch_size,
        )

        self.pipe.tokenizer.padding_side = "left"

        return self.pipe

    def _load_model_pipeline_8bit(self):

        self.pipe = pipeline(
            model=self.model_name,
            dtype=torch.float16,
            device_map="auto",
            model_kwargs={
                "quantization_config": (
                    self.quantization_config
                    if hasattr(self, "quantization_config")
                    else BitsAndBytesConfig(load_in_8bit=True)
                ),
            },
            batch_size=self.batch_size,
        )

        self.pipe.tokenizer.padding_side = "left"

        return self.pipe

    def get_input_in_model_format(self, system_prompt, question):
        messages = [
            {
                "role": "system",
                "content": system_prompt,
            },
            {
                "role": "user",
                "content": question,
            },
        ]
        return self.pipe.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

    # def handle_response(self, generated_text: str) -> tuple[str, dict]:
    #     """Parses the response that comes out of the model. Typically, the response contains both the
    #     input + all generated tokens. We split for the newly generated part using the model's start_of_turn tokens.
    #     Additionally, we use the thinking delimiter to separate reasoning traces from the final short answer.

    #     Args:
    #         generated_text (str): _description_

    #     Returns:
    #         str: short answer
    #         dict: full response dict with short answer, reasoning trace, and full response
    #     """

    #     response = generated_text.split(self.start_of_turn_tokens)[-1].strip()

    #     response_dict = {
    #         "short_answer": None,
    #         "reasoning_trace": None,
    #         "full_response": response,
    #     }

    #     if self.thinking_delim in response:
    #         parts = response.split(self.thinking_delim)
    #         reasoning_trace = parts[0].strip()
    #         answer_text = parts[-1].strip()  # may contain a json dict

    #         response_dict["reasoning_trace"] = reasoning_trace
    #         response_dict["full_response"] = response
    #     else:
    #         answer_text = response
    #     try:
    #         # Try parsing it with json (remove ```json ... ``` if present)
    #         response_json_text = answer_text.split("```json")[-1].split("```")[0]
    #         answer_dict = json.loads(response_json_text)
    #         short_answer = answer_dict.get("answer", None)
    #         if short_answer is not None:
    #             response_dict["short_answer"] = short_answer
    #     except Exception as e:
    #         print("Error parsing response as JSON: ", e)
    #         response_dict["short_answer"] = answer_text
    #         # return response

    #     return response_dict["short_answer"], response_dict

    def handle_response(self, generated_text: str) -> tuple[str, dict]:
        # print("\n\nFull generated text:\n", generated_text)
        response = generated_text.split(self.start_of_turn_tokens)[-1].strip()

        # print("\n\nNewly generated response:\n", response)

        response_dict = {
            "short_answer": None,
            "reasoning_trace": None,
            "full_response": response,
        }

        if self.thinking_delim in response:
            parts = response.split(self.thinking_delim)
            reasoning_trace = parts[0].strip()
            answer_text = parts[-1].strip()
            response_dict["reasoning_trace"] = reasoning_trace
        else:
            answer_text = response

        parsed = parse_llm_json(answer_text)

        if parsed and isinstance(parsed, dict) and "answer" in parsed:
            # print("\n\nParsed JSON answer: ", parsed)
            response_dict["short_answer"] = parsed.get("answer")
        else:
            fallback = regex_answer_fallback(answer_text)
            # print("\n\nFallback regex answer: ", fallback)
            if fallback is not None:
                response_dict["short_answer"] = fallback
            else:
                response_dict["short_answer"] = ""
                print("\n\nCould not extract answer from response.")

        return response_dict["short_answer"], response_dict


class GemmaModel(Model):
    def __init__(self, model_name, batch_size=1):
        super().__init__(model_name, batch_size)
        self.start_of_turn_tokens = "<start_of_turn>model\n"


class PhiModel(Model):
    def __init__(self, model_name, batch_size=4):
        super().__init__(model_name, batch_size)

        # if "mini" in model_name.lower():
        #     self.start_of_turn_tokens = "<|end|><|assistant|>"
        # else:
        self.start_of_turn_tokens = "<|im_start|>assistant<|im_sep|>"


class PhiMiniModel(Model):
    def __init__(self, model_name, batch_size=4):
        super().__init__(model_name, batch_size)
        self.start_of_turn_tokens = "<|end|><|assistant|>"
        # TODO: |system|

    def load_model_pipeline(self):
        self.pipe = pipeline(
            "text-generation",
            model=self.model_name,
            model_kwargs={"dtype": torch.float16, "attn_implementation": "eager"},
            # dtype=torch.bfloat16,
            device_map="auto",
            batch_size=self.batch_size,
        )

        self.pipe.tokenizer.padding_side = "left"

        return self.pipe


class GPTOSSModel(Model):
    def __init__(self, model_name, batch_size=4):
        super().__init__(model_name, batch_size)
        self.start_of_turn_tokens = "<|end|><|start|>assistant"
        self.thinking_delim = "assistantfinal"

        # self.load_model_pipeline = self._load_model_pipeline_8bit

    def load_model_pipeline(self):
        self.pipe = pipeline(
            model=self.model_name,
            # dtype=torch.float16,
            device_map="auto",
            batch_size=self.batch_size,
        )

        self.pipe.tokenizer.padding_side = "left"

        return self.pipe


class DSDistillModel(Model):
    def __init__(self, model_name, batch_size=4):
        super().__init__(model_name, batch_size)
        self.start_of_turn_tokens = "<｜Assistant｜>"
        # self.start_of_turn_tokens = "<think>"

        self.load_model_pipeline = self._load_model_pipeline_8bit


class DSLlamaModel(Model):
    def __init__(self, model_name, batch_size=4):
        super().__init__(model_name, batch_size)
        self.start_of_turn_tokens = "<｜Assistant｜>"
        # self.start_of_turn_tokens = "<think>"

        # self.load_model_pipeline = self._load_model_pipeline_8bit


class QwenModel(Model):
    def __init__(self, model_name, batch_size=4):
        super().__init__(model_name, batch_size)
        self.start_of_turn_tokens = "<|im_start|>assistant"

        self.quantization_config = FineGrainedFP8Config()

        if (
            "14B" in model_name
            or "32B" in model_name
            or "30B" in model_name
            or "Next" in model_name
        ):
            self.load_model_pipeline = self._load_model_pipeline_8bit

        # self.pipe.tokenizer.padding_side = "left"


class Llama33Model(Model):

    def __init__(self, model_name, batch_size=4):
        super().__init__(model_name, batch_size)
        self.start_of_turn_tokens = "<|start_header_id|>assistant<|end_header_id|>"

        self.load_model_pipeline = self._load_model_pipeline_4bit


class OlmoModel(Model):

    def __init__(self, model_name, batch_size=4):
        super().__init__(model_name, batch_size)
        self.start_of_turn_tokens = "<|im_start|>assistant"

        if "32B" in model_name:
            self.load_model_pipeline = self._load_model_pipeline_8bit
