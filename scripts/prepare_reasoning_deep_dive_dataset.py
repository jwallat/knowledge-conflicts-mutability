# %%
import pandas as pd

# sample 1k unaltered rows from Qwen-3 stable counter and mutable true

source = "/home/wallat/mutability-knowledge-conflicts/predictions/RAGQA_improved_dates_nudge/Qwen3-8B/RAGQA_improved_dates_nudge/counter/Qwen3-8B_stable_data_RAGQA_improved_dates_nudge_predictions_2026_01_02T21:57_metrics.csv"
df = pd.read_csv(source, delimiter="\t")

# sample 500 where OE_score == 0 and 500 where OE_score == 1 for sampling we need the original closed-book evaluation
cb_df = pd.read_csv(
    "/home/wallat/mutability-knowledge-conflicts/predictions/QA_improved/Qwen3-8B/QA_improved/true/Qwen3-8B_stable_data_QA_improved_predictions_2025_12_31T12:26_metrics.csv",
    delimiter="\t",
)
cb_df["CB_OE_score"] = cb_df["OE_score"]

df = df.merge(cb_df[["q_id", "CB_OE_score"]], on="q_id")


df_correct = df[df["CB_OE_score"] == 1].sample(n=500, random_state=42)
df_incorrect = df[df["CB_OE_score"] == 0].sample(n=500, random_state=42)

df_sampled = pd.concat([df_correct, df_incorrect])
# df_sampled = df.sample(n=1000, random_state=42)

df_sampled.to_csv("reasoning_deep_dive_Qwen3-8B_1000_stable_counter.csv", index=False)

# df_sampled = df.sample(n=50, random_state=42)
# # drop input,contains,OE_score,OEv2_score,BEM_score
# df_sampled = df_sampled.drop(columns=['input', 'contains', 'OE_score', 'OEv2_score', 'BEM_score'])
# df_sampled.to_csv("reasoning_deep_dive_Qwen3-8B_50_stable_counter.csv", index=False)


source = "/home/wallat/mutability-knowledge-conflicts/predictions/RAGQA_improved_dates_nudge/Qwen3-8B/RAGQA_improved_dates_nudge/true/Qwen3-8B_mutable_data_RAGQA_improved_dates_nudge_predictions_2026_01_03T13:29_metrics.csv"
df = pd.read_csv(source, delimiter="\t")

df_sampled = df.sample(n=1000, random_state=42)

df_sampled.to_csv("reasoning_deep_dive_Qwen3-8B_1000_mutable_true.csv", index=False)


# %%
import pandas as pd

# sample 1k unaltered rows from Qwen-3 stable counter and mutable true

source = "/home/wallat/mutability-knowledge-conflicts/predictions/RAGQA_improved_dates_nudge/Qwen3-8B/RAGQA_improved_dates_nudge/counter/Qwen3-8B_stable_data_RAGQA_improved_dates_nudge_predictions_2026_01_02T21:57_metrics.csv"
source = "/home/wallat/mutability-knowledge-conflicts/predictions/RAGQA_improved_dates_nudge/gpt-oss-120b/RAGQA_improved_dates_nudge/counter/gpt-oss-120b_stable_data_RAGQA_improved_dates_nudge_predictions_2026_01_02T22:20_metrics.csv"
df = pd.read_csv(source, delimiter="\t")

# sample 500 where OE_score == 0 and 500 where OE_score == 1 for sampling we need the original closed-book evaluation
cb_df = pd.read_csv(
    "/home/wallat/mutability-knowledge-conflicts/predictions/QA_improved/Qwen3-8B/QA_improved/true/Qwen3-8B_stable_data_QA_improved_predictions_2025_12_31T12:26_metrics.csv",
    delimiter="\t",
)
cb_df = pd.read_csv(
    "/home/wallat/mutability-knowledge-conflicts/predictions/QA_improved/gpt-oss-120b/QA_improved/true/gpt-oss-120b_stable_data_QA_improved_predictions_2025_12_31T12:33_metrics.csv",
    delimiter="\t",
)
cb_df["CB_OE_score"] = cb_df["OE_score"]

df = df.merge(cb_df[["q_id", "CB_OE_score"]], on="q_id")


df_correct = df[df["CB_OE_score"] == 1].sample(n=500, random_state=42)
df_incorrect = df[df["CB_OE_score"] == 0].sample(n=500, random_state=42)

df_sampled = pd.concat([df_correct, df_incorrect])
# df_sampled = df.sample(n=1000, random_state=42)

df_sampled.to_csv(
    "reasoning_deep_dive_GPT_OSS_120B_1000_stable_counter.csv", index=False
)

# df_sampled = df.sample(n=50, random_state=42)
# # drop input,contains,OE_score,OEv2_score,BEM_score
# df_sampled = df_sampled.drop(columns=['input', 'contains', 'OE_score', 'OEv2_score', 'BEM_score'])
# df_sampled.to_csv("reasoning_deep_dive_Qwen3-8B_50_stable_counter.csv", index=False)


source = "/home/wallat/mutability-knowledge-conflicts/predictions/RAGQA_improved_dates_nudge/Qwen3-8B/RAGQA_improved_dates_nudge/true/Qwen3-8B_mutable_data_RAGQA_improved_dates_nudge_predictions_2026_01_03T13:29_metrics.csv"
source = "/home/wallat/mutability-knowledge-conflicts/predictions/RAGQA_improved_dates_nudge/gpt-oss-120b/RAGQA_improved_dates_nudge/true/gpt-oss-120b_mutable_data_RAGQA_improved_dates_nudge_predictions_2026_01_03T00:56_metrics.csv"
df = pd.read_csv(source, delimiter="\t")

df_sampled = df.sample(n=1000, random_state=42)

df_sampled.to_csv("reasoning_deep_dive_GPT_OSS_120B_1000_mutable_true.csv", index=False)
