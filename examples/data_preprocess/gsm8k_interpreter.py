# /workspace/verl/scripts/preprocess_gsm8k_code_interpreter.py
# Copyright ...
# (same license header you use elsewhere)

import argparse
import os
import re
import datasets

def extract_solution(solution_str: str) -> str:
    m = re.search(r"#### (\-?[0-9\.\,]+)", solution_str)
    assert m is not None, "Could not parse ground-truth from GSM8K answer"
    return m.group(1).replace(",", "")

SYSTEM_INSTRUCTIONS = (
    "You are a math expert. Solve the question step by step.\n"
    "Reason step by step before any tool call.\n"
    "After your reasoning, call the `code_interpreter` tool at least once to compute/verify "
    "any arithmetic needed, then refine your answer if necessary.\n"
    "Put your final answer in the exact format: `#### <answer>`."
)

INSTRUCTION_FOLLOWING = "Let's think step by step and output the final answer after `####`."

def make_map_fn(split: str, data_source: str):
    def process_fn(example, idx):
        question_raw = example["question"]
        answer_raw   = example["answer"]
        gt = extract_solution(answer_raw)

        # Gentle nudge for the user turn
        user_msg = f"{question_raw} {INSTRUCTION_FOLLOWING}"

        # Dataset row expected by VeRL
        return {
            "data_source": data_source,
            "prompt": [
                {"role": "system", "content": SYSTEM_INSTRUCTIONS},
                {"role": "user",   "content": user_msg},
            ],
            "ability": "math",
            # Keep rule-style metadata; your tool will compute reward in calc_reward()
            "reward_model": {"style": "rule", "ground_truth": gt},
            "extra_info": {
                "split": split,
                "index": idx,
                "answer": answer_raw,
                "question": question_raw,
                # Tell VeRL to pass kwargs to the tool's lifecycle
                "need_tools_kwargs": True,
                "tools_kwargs": {
                    # IMPORTANT: use our tool name
                    "code_interpreter": {
                        "create_kwargs": {"ground_truth": gt, "extra_info": {"data_source": data_source}},
                        # You can add execute/calc_reward/release kwargs later if needed:
                        # "execute_kwargs": {},
                        # "calc_reward_kwargs": {},
                        # "release_kwargs": {},
                    }
                },
                "interaction_kwargs": {"query": question_raw, "ground_truth": gt},
            },
        }
    return process_fn

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--local_dir", default=None, help="(deprecated) use --local_save_dir")
    parser.add_argument("--hdfs_dir", default=None)
    parser.add_argument("--local_dataset_path", default=None, help="Optional local path to raw gsm8k")
    parser.add_argument("--local_save_dir", default="/workspace/verl/data/gsm8k_code_interpreter",
                        help="Output folder for train.parquet/test.parquet")
    args = parser.parse_args()

    data_source = "openai/gsm8k"
    ds = (datasets.load_dataset(args.local_dataset_path, "main")
        if args.local_dataset_path else datasets.load_dataset(data_source, "main"))

    train = ds["train"].map(make_map_fn("train", data_source), with_indices=True)
    test  = ds["test"].map(make_map_fn("test",  data_source), with_indices=True)

    out_dir = args.local_dir or args.local_save_dir
    if args.local_dir:
        print("Warning: Argument 'local_dir' is deprecated. Please use 'local_save_dir' instead.")
    os.makedirs(out_dir, exist_ok=True)

    train.to_parquet(os.path.join(out_dir, "train.parquet"))
    test.to_parquet(os.path.join(out_dir, "test.parquet"))
    print(f"Wrote: {os.path.join(out_dir, 'train.parquet')} and {os.path.join(out_dir, 'test.parquet')}")