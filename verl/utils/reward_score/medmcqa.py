import re

FORMAT_RE = re.compile(
    r"<think>.*?</think>\s*<answer>.*?</answer>", re.DOTALL
)
ANS_RE = re.compile(
    r"<answer>(.*?)</answer", re.DOTALL
)

def extract_final_answer(text: str) -> str:
    m = ANS_RE.search(text)
    return m.group(1).strip() if m else text.strip()

def mcq_reward(data_source: str, solution_str: str, ground_truth: str, extra_info: dict | None = None) -> float:
    try:
        pred = extract_final_answer(solution_str)
        correct = 1.0 if pred.strip() == str(ground_truth).strip() else 0.0
        format = 1.0 if FORMAT_RE.fullmatch(solution_str) else 0.0
        return float(correct + format)
    except Exception:
        return 0.0

def format_only_reward(data_source: str, solution_str: str, ground_truth: str, extra_info: dict | None = None) -> float:
    return 1.0 if FORMAT_RE.fullmatch(solution_str) else 0.0