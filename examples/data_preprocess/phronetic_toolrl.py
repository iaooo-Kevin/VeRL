import argparse
import os
import re
import datasets

SystemInstructions = """
You are a problem-solving coding assistant. For each user question:

1) Think step by step (briefly).
2) Use the `code_interpreter` tool at least once BEFORE giving the final answer and refine your answer if necessary.
3) Provide a COMPLETE Python script (include any required imports) wrapped EXACTLY like:

<code>
```python
# your script here
</code>

The script must PRINT the final result in the exact format the user requested (e.g., number only, JSON array, HH:MM).
No external I/O, no network calls, no input(); keep scripts minimal and deterministic.

After using the tool and checking the result, output the final answer wrapped in XML tags:
<answer>FINAL_VALUE</answer>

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

USER_NUDGE = "Let's think step by step, use the code_interpreter tool if helpful, and wrap the final answer inside <answer> </answer>."

def make_map_fn(split: str, data_source: str):
    def process_fn(example, idx):
        question = example['prompt']
        answer = example['answer']
        gt = answer.strip()
        return {
            "data_source": data_source,
            "agent_name": "tool_agent",
            "prompt": [
                {"role": "system", "content": SystemInstructions},
                {"role": "user",   "content": f"{question}\n\n{USER_NUDGE}"},
            ],
            "ability": "math",
            "reward_model": {"style": "rule", "ground_truth": gt},
            "extra_info": {
                "split": split,
                "index": idx,
                "question": question,
                "answer": answer,
                "need_tools_kwargs": True,
                "tools_kwargs": {
                    "code_interpreter": {
                        "create_kwargs": {
                            "ground_truth": gt,
                            "extra_info": {"data_source": data_source},
                        },
                    }
                },
                "interaction_kwargs": {"query": question, "ground_truth": gt},
            },
        }
    return process_fn

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--local_dataset_path", default=None, help='Optional local path to the dataset')
    ap.add_argument("--local_save_dir", default='/workspace/verl/data/phronetic_toolrl', help='Output directory for train/test.parquet')
    args = ap.parse_args()
    data_source = 'phronetic-ai/ToolRL'
    ds = (datasets.load_dataset(args.local_dataset_path, "default") if args.local_dataset_path else datasets.load_dataset(data_source, "default"))
    train = ds['train'].map(make_map_fn("train", data_source), with_indices=True)
    test = ds['test'].map(make_map_fn("test", data_source), with_indices=True)

    os.makedirs(args.local_save_dir, exist_ok=True)
    train.to_parquet(os.path.join(args.local_save_dir, "train.parquet"))
    test.to_parquet(os.path.join(args.local_save_dir, "test.parquet"))
    print("Wrote:", os.path.join(args.local_save_dir, "train.parquet"),
        "and", os.path.join(args.local_save_dir, "test.parquet"))