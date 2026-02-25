#!/usr/bin/env python3
"""
Parallel scaling inference script for OLMo models.
Supports pass@k for k=1,2,4,8,16,32,64,128 with multiple sampling strategies.
"""

import sys
import argparse
import torch
import numpy as np
import json
import os
from datetime import datetime

sys.path.append("/n/home01/mkulkarni/projects/M1/pretraining/inference")
from math_inference import (
    load_olmo_model,
    load_math_dataset,
    generate_for_problems,
    evaluate_results,
    create_sampler,
    set_seed,
    log_results_to_wandb,
    evaluate_answer
)
from math_verifier import get_llm_answer
import wandb


def save_generations_data(all_results, checkpoint_path, dataset, max_steps, sampler, n_samples):
    """Save all generations data to a JSONL file in the checkpoint directory."""

    # Extract checkpoint directory
    if os.path.isfile(checkpoint_path):
        checkpoint_dir = os.path.dirname(checkpoint_path)
    else:
        checkpoint_dir = checkpoint_path

    # Create output filename
    output_filename = f"generations_{max_steps}_{dataset}.jsonl"
    output_path = os.path.join(checkpoint_dir, output_filename)


    print(f"Saving generations data to: {output_path}")

    with open(output_path, 'w') as f:
        for question_id, result in enumerate(all_results):
            # Process each generation for this question
            generations = []
            for generation in result["generated_answers"]:
                try:
                    extracted_answer, _ = get_llm_answer(generation)
                    is_correct = evaluate_answer(generation, result["correct_answer"])
                except:
                    extracted_answer = None
                    is_correct = False

                generations.append({
                    "generation": generation,
                    "extracted_answer": extracted_answer,
                    "correct": is_correct
                })

            # Create record for this question
            question_record = {
                "question_id": question_id,
                "question": result["question"],
                "solution": result["correct_answer"],  # This contains the full solution
                "correct_answer": result["correct_answer"],
                "generations": generations,
                "temperature": getattr(sampler, 'temperature', None),
                "top_k": getattr(sampler, 'k', None),
                "top_p": getattr(sampler, 'p', None),
                "max_gen_length": max_steps,
                "dataset": dataset,
                "n_samples": n_samples
            }

            # Write as JSONL
            f.write(json.dumps(question_record, default=str) + '\n')

    print(f"Saved {len(all_results)} questions with {n_samples} generations each")


def run_parallel_scaling(
    run_id: str,
    run_name: str, 
    checkpoint_path: str,
    project: str,
    entity: str,
    n_samples: int = 64,
    max_steps: int = 1024,
    temperature: float = None,
    top_k: int = None,
    top_p: float = None,
    seed: int = 42,
    datasets: list = None
):
    """Run parallel scaling inference with configurable parameters."""
    
    if datasets is None:
        datasets = ["gsm8k", "math"]
    
    # Set seed for reproducibility
    set_seed(seed)
    print(f"Random seed set to: {seed}")
    
    # Initialize wandb
    wandb_run = None
    if project:
        wandb_run = wandb.init(
            project=project,
            entity=entity,
            id=run_id,
            name=run_name,
            resume="allow",
            config={
                "scaling_type": "parallel",
                "n_samples": n_samples,
                "max_steps": max_steps,
                "temperature": temperature,
                "top_k": top_k,
                "top_p": top_p,
                "seed": seed,
                "checkpoint": checkpoint_path
            }
        )
    
    for dataset in datasets:
        if dataset == "gsm8k":
            max_steps = 1024
        elif dataset == "math":
            max_steps = 2048
        try:
            print(f"\n{'='*50}")
            print(f"Processing dataset: {dataset}")
            print(f"{'='*50}")
            
            # Load model and data
            model, tokenizer, is_hybrid = load_olmo_model(checkpoint_path)
            problems = load_math_dataset(dataset)
            
            print(f"Loaded {len(problems)} problems from {dataset}")
            print(f"Model type: {'Hybrid' if is_hybrid else 'Standard'}")
            
            # Create sampler with specified parameters
            sampler = create_sampler(top_k=top_k, top_p=top_p, temperature=temperature)
            print(f"Using sampler: {type(sampler).__name__}")
            if hasattr(sampler, 'temperature') and sampler.temperature != 1.0:
                print(f"  Temperature: {sampler.temperature}")
            if hasattr(sampler, 'k'):
                print(f"  Top-k: {sampler.k}")
            if hasattr(sampler, 'p'):
                print(f"  Top-p: {sampler.p}")
            
            # Generate responses
            all_results = generate_for_problems(
                model, tokenizer, problems, 
                num_samples=n_samples, 
                max_steps=max_steps, 
                batch_size=64, 
                sampler=sampler
            )
            
            # Define k values for evaluation (powers of 2 up to n_samples, capped at 128)
            k_values = []
            k = 1
            while k <= min(n_samples, 128):
                k_values.append(k)
                k *= 2
            
            print(f"Evaluating with k_values: {k_values}")
            
            # Evaluate results
            pass_at_k_totals, maj_at_k_totals = evaluate_results(all_results, k_values)

            if wandb_run:
                log_results_to_wandb(
                    wandb_run, dataset, max_steps, 
                    pass_at_k_totals, maj_at_k_totals, 
                    len(problems), "parallel"
                )

            save_generations_data(all_results, checkpoint_path, dataset, max_steps, sampler, n_samples)

            
            # Print results
            print(f"\\nResults for {dataset}:")
            for k in k_values:
                pass_accuracy = pass_at_k_totals[k] / len(problems)
                maj_accuracy = maj_at_k_totals[k] / len(problems)
                print(f"Pass@{k}: {pass_at_k_totals[k]}/{len(problems)} = {pass_accuracy:.1%}")
                print(f"Maj@{k}: {maj_at_k_totals[k]}/{len(problems)} = {maj_accuracy:.1%}")
            
            # Clean up GPU memory
            del model, tokenizer
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                
        except Exception as e:
            print(f"Error processing {dataset}: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    # Finish wandb run
    if wandb_run:
        wandb_run.finish()
    
    print("\\nParallel scaling inference completed!")


def main():
    parser = argparse.ArgumentParser(description="Run parallel scaling inference on OLMo models")
    parser.add_argument("--run_id", required=True, help="WandB run ID")
    parser.add_argument("--run_name", required=True, help="WandB run name")
    parser.add_argument("--checkpoint_path", required=True, help="Path to model checkpoint")
    parser.add_argument("--project", required="olmo-debug", help="WandB project name")
    parser.add_argument("--entity", required="m2kulkarni-research", help="WandB entity name")
    
    # Scaling parameters
    parser.add_argument("--n_samples", type=int, default=64, help="Number of samples to generate (1-128)")
    parser.add_argument("--max_steps", type=int, default=1024, help="Maximum generation steps")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    
    # Sampling parameters
    parser.add_argument("--temperature", type=float, default=None, help="Temperature for sampling")
    parser.add_argument("--top_k", type=int, default=None, help="Top-k sampling parameter")
    parser.add_argument("--top_p", type=float, default=None, help="Top-p (nucleus) sampling parameter")
    
    # Dataset selection
    parser.add_argument("--datasets", nargs="+", default=["gsm8k", "math"], 
                       help="Datasets to evaluate on")
    
    args = parser.parse_args()
    
    # Validate n_samples
    if args.n_samples < 1 or args.n_samples > 128:
        raise ValueError("n_samples must be between 1 and 128")
    
    print(f"Starting parallel scaling inference...")
    print(f"Checkpoint: {args.checkpoint_path}")
    print(f"Samples: {args.n_samples}, Max steps: {args.max_steps}")
    print(f"Datasets: {args.datasets}")
    
    run_parallel_scaling(
        run_id=args.run_id,
        run_name=args.run_name,
        checkpoint_path=args.checkpoint_path,
        project=args.project,
        entity=args.entity,
        n_samples=args.n_samples,
        max_steps=args.max_steps,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        seed=args.seed,
        datasets=args.datasets
    )


if __name__ == "__main__":
    main()
