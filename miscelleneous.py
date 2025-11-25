"""
A simple script to help push locally saved models to huggingface hub.
"""

from transformers import AutoModelForCausalLM, AutoTokenizer, AutoProcessor, AutoModelForImageTextToText
import torch
import argparse
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def main():
    parser = argparse.ArgumentParser(description="Push model to Hugginface Hub.")
    parser.add_argument("--model_path", type=str, required=True, help='Path to the local model directory (should contain safetensors, config.json and tokeniser files)')
    parser.add_argument("--hub_repo", type=str, required=True, help='Huggingface Hub repository name (e.g johnDoe/my-model)')
    parser.add_argument("--use_image_text_model", action='store_true', help='Set this flag if using a multi-modal model like Qwen-VL')
    args = parser.parse_args()

    if args.use_image_text_model:
        model = AutoModelForImageTextToText.from_pretrained(args.model_path, torch_dtype=torch.bfloat16)
        processor = AutoProcessor.from_pretrained(args.model_path, use_fast=True)
        try:
            model.push_to_hub(args.hub_repo, private = False)
            processor.push_to_hub(args.hub_repo, private = False)
        except Exception as e:
            raise RuntimeError(f'Failed to push model and processor to hub: {e}')
    else:
        model = AutoModelForCausalLM.from_pretrained(args.model_path, torch_dtype=torch.bfloat16)
        tokeniser = AutoTokenizer.from_pretrained(args.model_path, use_fast=True)
        try:
            model.push_to_hub(args.hub_repo, private = False)
            tokeniser.push_to_hub(args.hub_repo, private = False)
        except Exception as e:
            raise RuntimeError(f'Failed to push model and tokeniser to hub: {e}')
        
    logger.info(f'Successfully pushed model from {args.model_path} to Huggingface Hub repository {args.hub_repo}')

if __name__ == "__main__":
    main()