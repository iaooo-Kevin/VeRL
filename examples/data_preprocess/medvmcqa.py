import argparse
import os
import datasets
from verl.utils.hdfs_io import makedirs, copy

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--local_dir", default='~/data/medvmcqa')
    parser.add_argument("--hfds_dir", default=None)
    args = parser.parse_args()

    source = "phronetic-ai/MedVMCQA"
    dataset = datasets.load_dataset(source)
    train_dataset = dataset['train']
    try:
        test_dataset = dataset['test']
    except KeyError:
        test_dataset = dataset.train_test_split(test_size=0.1)['test']
    instructions = (
        r"You FIRST think about the reasoning process as an internal monologue and then provide the final answer. "
        r"The reasoning process MUST BE enclosed within <think> </think> tags. "
        r"The final answer MUST BE put in <answer> </answer> tags."
    )
    
    def make_map_fn(split):
        def process_fn(example, idx):
            problem = example.pop("question")
            prompt = problem + " " + instructions
            answer = example.pop("answer")
            images = example.pop("image")
            data = {
                "data_source": source,
                "prompt": [
                    {
                        "role": "user",
                        "content": "prompt"
                    }
                ],
                "images": images if isinstance(images, list) else [images],
                "reward_model": {"style": "rule", "ground_truth": str(answer).strip()},
                "extra_info": {
                    "split": split,
                    "index": idx,
                    "answer": answer,
                    "question": problem,
                },
            }
            return data
        return process_fn
    train_dataset = train_dataset.map(function=make_map_fn("train"), with_indices=True)
    test_dataset = test_dataset.map(function=make_map_fn('test'), with_indices=True)

    local_dir = args.local_dir
    hfds_dir = args.hfds_dir
    train_dataset.to_parquet(os.path.join(local_dir, "train.parquet"))
    test_dataset.to_parquet(os.path.join(local_dir, "test.parquet"))

    if hfds_dir is not None:
        makedirs(hfds_dir, exist_ok=True)
        copy(src=local_dir, dst=hfds_dir)
