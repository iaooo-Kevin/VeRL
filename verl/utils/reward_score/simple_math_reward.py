import re
from typing import Any, Optional

def normalise(x: str) -> str:
    if not isinstance(x, str): 
        return ""
    m = re.search(r"-?\d+(?:\.\d+)?", x.strip())
    return m.group(0) if m else x.strip().lower()

def compute_score(
        data_source: str,
        solution_str: str,
        ground_truth: str,
        extra_info: Optional[dict[str, Any]] = None
) -> float:
    return 1.0 if normalise(solution_str)==normalise(str(ground_truth)) else 0.0