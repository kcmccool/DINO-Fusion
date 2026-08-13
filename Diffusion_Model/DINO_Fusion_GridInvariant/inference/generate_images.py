import argparse
import time
from pathlib import Path
import torch
from accelerate import Accelerator
from pipelines.pipeline_tensor import PerceiverDiffusionPipeline
from pipelines.constraints import *
from utils import save_generated_tokens

# Dictionary mapping constraint names to their classes
AVAILABLE_CONSTRAINTS = {
    'zero_mean': ZeroMeanConstraint,
    'gradient_zero_mean': GradientZeroMeanConstraint,
    'border_zero': BorderZeroConstraint
}

def get_constraints(constraint_names):
    """Create constraint objects from their names"""
    constraints = []
    for name in constraint_names:
        if name not in AVAILABLE_CONSTRAINTS:
            raise ValueError(f"Unknown constraint: {name}. Available constraints: {list(AVAILABLE_CONSTRAINTS.keys())}")
        constraints.append(AVAILABLE_CONSTRAINTS[name]())
    return constraints

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Generate grid-invariant token states using Perceiver Diffusion")
    parser.add_argument("--model_path", type=str, required=True, help="Path of the trained Perceiver diffusion model")
    parser.add_argument("--batch", type=int, default=8, help="Number of generated sample states")
    parser.add_argument("--inf_steps", type=int, default=1000, help="Number of diffusion inference steps")
    parser.add_argument("--seed", type=int, default=0, help="Random seed to use (-1 for unseeded)")
    parser.add_argument("--constraints", nargs="*", choices=AVAILABLE_CONSTRAINTS.keys(),
                        default=[], help="List of physical constraints to apply during sampling")
    args = parser.parse_args()

    # Initialize accelerator
    accelerator = Accelerator()
    device = accelerator.device

    print("Importing Perceiver diffusion pipeline...")
    pipeline = PerceiverDiffusionPipeline.from_pretrained(args.model_path).to(device)
    pipeline.constraints = get_constraints(args.constraints)

    generator = torch.Generator(device=device)
    if args.seed != -1:
        print(f"Initializing with seed: {args.seed}")
        generator.manual_seed(args.seed)

    print(f"Executing token generation on {device}...")
    tokens = pipeline(
        batch_size=args.batch,
        num_inference_steps=args.inf_steps,
        generator=generator,
        return_dict=False
    )[0]

    # Gather results if using distributed training
    if accelerator.num_processes > 1:
        tokens = accelerator.gather(tokens)

    # Construct path structure
    constraint_str = '_'.join(args.constraints) if args.constraints else 'no_constraints'
    timestr = time.strftime("%Y%m%d-%H%M%S")
    outpath = Path(args.model_path) / 'inference' / f'infesteps_{args.inf_steps}' / f'constraints_{constraint_str}' / f'{timestr}.png'
    outpath.parent.mkdir(exist_ok=True, parents=True)

    # Ensure tensors are on CPU for saving
    tokens = tokens.cpu()
    save_generated_tokens(tokens, outpath)
    print(f"Generated tokens saved at {outpath}")