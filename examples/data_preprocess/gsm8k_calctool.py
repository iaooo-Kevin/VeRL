# /workspace/verl/scripts/preprocess_gsm8k_calc_tool.py
import argparse, os, re
import datasets

def extract_solution(solution_str: str) -> str:
    m = re.search(r"#### (\-?[0-9\.\,]+)", solution_str)
    assert m is not None, "Could not parse ground-truth from GSM8K answer"
    return m.group(1).replace(",", "")

SYSTEM_INSTRUCTIONS = """
You are a math expert. You are given a question and you need to solve it step by step. Reasoning step by step before any tool call. You should use the `code_interpreter` tool after step by step solving the question, before generating the final answer at least once and refine your answer if necessary. Put your final answer in the format of `#### <answer>`.

# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{"type": "function", "function": {"name": "code_interpreter", "description": "A tool for executing code.", "parameters": {"type": "object", "properties": {"code": {"type": "string", "description": "The code to execute."}}, "required": ["code"]}, "strict": false}}
</tools>

For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{"name": <function-name>, "arguments": <args-json-object>}
</tool_call>
"""
USER_NUDGE = "Let's think step by step and output the final answer after `####`."

def make_map_fn(split: str, data_source: str):
    def process_fn(example, idx):
        q_raw = example["question"]
        a_raw = example["answer"]
        gt = extract_solution(a_raw)

        return {
            "data_source": data_source,
            "agent_name": "tool_agent",
            "prompt": [
                {"role": "system", "content": SYSTEM_INSTRUCTIONS},
                {"role": "user",   "content": q_raw},
            ],
            "ability": "math",
            # keep GT around; tool's calc_reward will use the copy from create_kwargs
            "reward_model": {"style": "rule", "ground_truth": gt},
            "extra_info": {
                "split": split,
                "index": idx,
                "question": q_raw,
                "answer": a_raw,
                "need_tools_kwargs": True,
                "tools_kwargs": {
                    # IMPORTANT: tool name matches Gsm8kTool schema
                    "code_interpreter": {
                        "create_kwargs": {
                            "ground_truth": gt,
                            "extra_info": {"data_source": data_source},
                        },
                        # execute/calc_reward/release kwargs not needed for now
                    }
                },
                "interaction_kwargs": {"query": q_raw, "ground_truth": gt},
            },
        }
    return process_fn

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--local_dataset_path", default=None, help="Optional local path to raw GSM8K")
    ap.add_argument("--local_save_dir", default="/workspace/verl/data/gsm8k_calc_tool",
                    help="Output dir for train.parquet/test.parquet")
    args = ap.parse_args()

    data_source = "openai/gsm8k"
    ds = (datasets.load_dataset(args.local_dataset_path, "main")
        if args.local_dataset_path else datasets.load_dataset(data_source, "main"))

    train = ds["train"].map(make_map_fn("train", data_source), with_indices=True)
    test  = ds["test"].map(make_map_fn("test",  data_source), with_indices=True)

    os.makedirs(args.local_save_dir, exist_ok=True)
    train.to_parquet(os.path.join(args.local_save_dir, "train.parquet"))
    test.to_parquet(os.path.join(args.local_save_dir, "test.parquet"))
    print("Wrote:", os.path.join(args.local_save_dir, "train.parquet"),
        "and", os.path.join(args.local_save_dir, "test.parquet"))
