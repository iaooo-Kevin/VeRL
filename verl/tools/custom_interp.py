import logging
import os
from typing import Any
from verl.tools.base_tool import OpenAIFunctionToolSchema
from verl.tools.sandbox_fusion_tools import SandboxFusionTool
from verl.utils.reward_score import gsm8k
# from verl.utils.reward_score import compute_score as compute_phronetic_reward
from verl.utils.reward_score.phronetic_toolrl import compute_score as compute_phronetic_reward
from verl.utils.rollout_trace import rollout_trace_op
import re

logger = logging.getLogger(__name__)

class CustomSandboxTool(SandboxFusionTool):
    def __init__(self, config: dict, tool_schema: OpenAIFunctionToolSchema):
        super().__init__(config, tool_schema)
        self.pattern = re.compile(
            r"```python(.*?)```", re.DOTALL
        )
    @rollout_trace_op
    async def execute(self, instance_id: str, parameters: dict[str, Any], **kwargs) -> tuple[str, float, dict]:
        code = parameters["code"]
        logger.info(f'Found code: {code}')
        match = self.pattern.findall(code)
        if match:
            code = match[0].strip()
        lines = code.split("\n")
        for i, line in reversed(list(enumerate(lines))):
            if line=="":
                continue
            if not lines[i].startswith("print"):
                lines[i] = f"print({line})"
            break
        code = "\n".join(lines)
        timeout = parameters.get("timeout", self.default_timeout)
        language = parameters.get("language", self.default_language)
        if not isinstance(code, str):
            code = str(code)
        result = await self.execution_pool.execute.remote(self.execute_code, instance_id, code, timeout, language)
        return result, None, None #Since there is no intrinsic reward for calling the tool.
    
def compute_score(data_source, solution_str, ground_truth, extra_info: dict | None):
    result = gsm8k.compute_score(
        solution_str,
        ground_truth,
        method="strict"
    )
    # num_turns = extra_info['num_turns']
    return result