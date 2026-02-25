import argparse
import json
import os
import sys
import random
import torch
from pathlib import Path
import numpy as np
from tqdm import tqdm
from collections import Counter
import wandb

sys.path.append("/n/home01/mkulkarni/projects/M1")
from transformers import AutoTokenizer
from datasets import load_dataset
from OLMo.olmo.model import OLMo
from OLMo.olmo.beam_search import DeterministicSampler, TopKSampler, TopPSampler, MultinomialSampler
from math_verifier import get_llm_answer
from math_verify import parse, verify


def create_sampler(top_k=None, top_p=None, temperature=None):
    if temperature == 0 or top_k == 1:
        return DeterministicSampler()
    if top_k is not None:
        return TopKSampler(k=int(top_k), temperature=temperature or 1.0)
    if top_p is not None:
        return TopPSampler(p=float(top_p), temperature=temperature or 1.0)
    if temperature is not None:
        return MultinomialSampler(temperature=temperature)
    return DeterministicSampler()


def load_olmo_model(checkpoint_path: str):
    print(f"Loading model from: {checkpoint_path}")
    
    model = OLMo.from_checkpoint(checkpoint_path, device="cuda")
    model = model.to(torch.bfloat16).eval()

    tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-2-7b-hf")
    tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "left"
    model.config.eos_token_id = tokenizer.eos_token_id
    
    print(f"Model loaded with {sum(p.numel() for p in model.parameters()):,} parameters")
    
    # Check if this is a hybrid model
    has_hybrid_blocks = False
    if hasattr(model.config, 'mamba') and model.config.mamba is not None and model.config.mamba.layers:
        has_hybrid_blocks = True
        print(f"Detected Mamba blocks at layers: {model.config.mamba.layers}")
    if hasattr(model.config, 'gdn') and model.config.gdn is not None and model.config.gdn.layers:
        has_hybrid_blocks = True
        print(f"Detected GDN blocks at layers: {model.config.gdn.layers}")
    if hasattr(model.config, 'mesa') and model.config.mesa is not None and model.config.mesa.layers:
        has_hybrid_blocks = True
        print(f"Detected MESA blocks at layers: {model.config.mesa.layers}")
    
    return model, tokenizer, has_hybrid_blocks


def load_math_dataset(dataset_name: str):
    if dataset_name == "gsm8k":
        dataset = load_dataset("gsm8k", "main")["test"]
        return [(ex["question"], ex["answer"]) for ex in dataset]
    elif dataset_name == "math":
        dataset = load_dataset("HuggingFaceH4/MATH-500")["test"] 
        return [(ex["problem"], ex["solution"]) for ex in dataset]
    elif dataset_name == "aime":
        dataset = load_dataset("gneubig/aime-1983-2024")["train"]
        return [(ex["question"], ex["answer"]) for ex in dataset]
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")


def generate_answers(model, tokenizer, questions: list, max_steps: int = 512, sampler=None):
    """Generate answers using the unified OLMo interface - works for both standard and hybrid models."""
    if not questions:
        return []
    
    inputs = tokenizer(
        questions, 
        return_tensors="pt", 
        padding=True, 
        truncation=True,
        max_length=256
    ).to("cuda")
    
    input_ids = inputs["input_ids"]
    attention_mask = inputs["attention_mask"] if "attention_mask" in inputs else None

    with torch.no_grad():
        outputs = model.generate(
            input_ids,
            attention_mask=attention_mask,
            max_steps=max_steps,
            sampler=sampler
        )
        # outputs.token_ids: [batch_size, beam_size, max_steps]
        # We'll take the first beam for each sample
        generated_tokens = outputs.token_ids[:, 0, :]  # [batch_size, max_steps]
        generated_texts = [
            tokenizer.decode(generated_tokens[i], skip_special_tokens=True).strip()
            for i in range(generated_tokens.shape[0])
        ]
    return generated_texts


def generate_for_problems(model, tokenizer, problems: list, num_samples: int, max_steps: int = 512, batch_size: int = 16, sampler=None):
    all_results = []
    
    all_prompts = []
    prompt_to_problem = []
    
    for prob_idx, (question, _) in enumerate(problems):
        for sample_idx in range(num_samples):
            all_prompts.append(question)
            prompt_to_problem.append(prob_idx)
    
    print(f"Generating {len(all_prompts)} total samples in batches of {batch_size}...")
    
    all_generated = []
    for i in tqdm(range(0, len(all_prompts), batch_size), desc="Generating"):
        batch_prompts = all_prompts[i:i+batch_size]
        batch_answers = generate_answers(model, tokenizer, batch_prompts, max_steps, sampler)
        all_generated.extend(batch_answers)
        
        if i % (batch_size * 4) == 0:
            torch.cuda.empty_cache()
    
    for prob_idx, (question, answer) in enumerate(problems):
        problem_answers = []
        for gen_idx, prompt_prob_idx in enumerate(prompt_to_problem):
            if prompt_prob_idx == prob_idx:
                problem_answers.append(all_generated[gen_idx])
        
        all_results.append({
            "question": question,
            "correct_answer": answer,
            "generated_answers": problem_answers
        })
        print("*"*100)
        print(all_results[-1]["question"])
        print(all_results[-1]["generated_answers"])
        print(all_results[-1]["correct_answer"])
        print("*"*100)
    
    return all_results


def evaluate_answer(generated_answer: str, correct_answer: str):
    try:
        pred, _ = get_llm_answer(generated_answer)
        gt = parse(correct_answer)
        return verify(gt, pred)
    except:
        return False


def compute_pass_at_k(answers: list, correct_answer: str, k_values: list):
    pass_at_k = {}
    for k in k_values:
        if k > len(answers):
            continue
        any_correct = any(evaluate_answer(ans, correct_answer) for ans in answers[:k])
        pass_at_k[k] = any_correct
    return pass_at_k


def compute_majority_vote(answers: list, correct_answer: str, k: int = None):
    if k is not None:
        answers = answers[:k]
    
    parsed_to_original = {}
    parsed_answers = []
    parsed_strings = []
    
    for answer in answers:
        try:
            pred, _ = get_llm_answer(answer)
            if isinstance(pred, str):
                parsed_strings.append(pred)
                parsed_to_original[pred] = answer
            else:
                parsed_answers.append(pred)
                parsed_to_original[str(pred)] = answer
        except:
            continue
    
    if parsed_answers:
        counter = Counter(str(ans) for ans in parsed_answers)
        most_common = counter.most_common(1)[0][0]
        original_answer = parsed_to_original[most_common]
        return evaluate_answer(original_answer, correct_answer)
    
    if parsed_strings:
        counter = Counter(parsed_strings)
        most_common = counter.most_common(1)[0][0]
        original_answer = parsed_to_original[most_common]
        return evaluate_answer(original_answer, correct_answer)
    
    return False


def compute_maj_at_k(answers: list, correct_answer: str, k_values: list):
    maj_at_k = {}
    for k in k_values:
        if k > len(answers):
            continue
        maj_correct = compute_majority_vote(answers, correct_answer, k)
        maj_at_k[k] = maj_correct
    return maj_at_k


def evaluate_results(all_results: list, k_values: list):
    pass_at_k_totals = {k: 0 for k in k_values}
    maj_at_k_totals = {k: 0 for k in k_values}
    
    print("Evaluating results...")
    for result in tqdm(all_results, desc="Evaluating"):
        generated_answers = result["generated_answers"]
        correct_answer = result["correct_answer"]
        
        pass_at_k_result = compute_pass_at_k(generated_answers, correct_answer, k_values)
        for k in k_values:
            if k in pass_at_k_result and pass_at_k_result[k]:
                pass_at_k_totals[k] += 1
        
        maj_at_k_result = compute_maj_at_k(generated_answers, correct_answer, k_values)
        for k in k_values:
            if k in maj_at_k_result and maj_at_k_result[k]:
                maj_at_k_totals[k] += 1
        
        result["pass_at_k"] = pass_at_k_result
        result["maj_at_k"] = maj_at_k_result
    
    return pass_at_k_totals, maj_at_k_totals


def log_results_to_wandb(wandb_run, dataset: str, max_steps: int, pass_at_k_totals: dict, maj_at_k_totals: dict, num_problems: int, scaling_type: str = "parallel"):
    if wandb_run is None:
        return
    
    for k in pass_at_k_totals.keys():
        pass_k = pass_at_k_totals[k] / num_problems
        maj_k = maj_at_k_totals[k] / num_problems
        
        log_dict = {
            f"iclr/acc_{dataset}_{max_steps}_pass": pass_k,
            f"iclr/acc_{dataset}_{max_steps}_maj": maj_k,
            f"scaling_type": scaling_type,
            "n_samples": k
        }
        wandb_run.log(log_dict)
    
    for k in pass_at_k_totals.keys():
        pass_k = pass_at_k_totals[k] / num_problems
        maj_k = maj_at_k_totals[k] / num_problems
        wandb_run.summary[f"eval/acc_{dataset}_{max_steps}_pass@{k}"] = pass_k
        wandb_run.summary[f"eval/acc_{dataset}_{max_steps}_maj@{k}"] = maj_k


def set_seed(seed: int):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # For deterministic behavior (though this may affect performance)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def main():
    parser = argparse.ArgumentParser(description="Run math inference on OLMo models")
    parser.add_argument("checkpoint", help="Path to OLMo checkpoint")
    parser.add_argument("--dataset", choices=["gsm8k", "math", "aime"], default="gsm8k")
    parser.add_argument("--num_problems", type=int, default=None, help="Number of problems to solve")
    parser.add_argument("--num_samples", type=int, default=1, help="Number of samples per problem")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size for generation")
    parser.add_argument("--max_steps", type=int, default=512, help="Max generation steps")
    parser.add_argument("--save_results", action="store_true", help="Save detailed results to file")
    parser.add_argument("--temperature", type=float, default=None, help="Temperature for sampling")
    parser.add_argument("--top_k", type=int, default=None, help="Top-k sampling parameter")
    parser.add_argument("--top_p", type=float, default=None, help="Top-p (nucleus) sampling parameter")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument("--wandb_project", type=str, default=None, help="WandB project name")
    parser.add_argument("--wandb_entity", type=str, default=None, help="WandB entity name")
    parser.add_argument("--wandb_run_id", type=str, default=None, help="WandB run ID")
    parser.add_argument("--wandb_run_name", type=str, default=None, help="WandB run name")
    parser.add_argument("--scaling_type", type=str, default="parallel", choices=["parallel", "sequential"], help="Type of scaling")
    
    args = parser.parse_args()
    
    set_seed(args.seed)
    print(f"Random seed set to: {args.seed}")
    
    model, tokenizer, is_hybrid = load_olmo_model(args.checkpoint)
    problems = load_math_dataset(args.dataset)
    
    if args.num_problems:
        problems = problems[:args.num_problems]
    
    print(f"\nSolving {len(problems)} {args.dataset} problems with {args.num_samples} samples each...")
    print(f"Using batch size: {args.batch_size}")
    print(f"Model type: {'Hybrid' if is_hybrid else 'Standard'}")
    
    sampler = create_sampler(top_k=args.top_k, top_p=args.top_p, temperature=args.temperature)
    print(f"Using sampler: {type(sampler).__name__}")
    if hasattr(sampler, 'temperature') and sampler.temperature != 1.0:
        print(f"  Temperature: {sampler.temperature}")
    if hasattr(sampler, 'k'):
        print(f"  Top-k: {sampler.k}")
    if hasattr(sampler, 'p'):
        print(f"  Top-p: {sampler.p}")
    
    all_results = generate_for_problems(
        model, tokenizer, problems, args.num_samples, args.max_steps, 
        args.batch_size, sampler
    )
    
    # Evaluate results
    k_values = 2**np.arange(np.log2(args.num_samples).astype(int)+1)
    pass_at_k_totals, maj_at_k_totals = evaluate_results(all_results, k_values)
    
    wandb_run = None
    if args.wandb_project:
        wandb_run = wandb.init(
            project=args.wandb_project,
            entity=args.wandb_entity,
            id=args.wandb_run_id,
            name=args.wandb_run_name,
            resume="must" if args.wandb_run_id else None
        )
    
    if wandb_run:
        log_results_to_wandb(wandb_run, args.dataset, args.max_steps, pass_at_k_totals, maj_at_k_totals, len(problems), args.scaling_type)
    
    print(f"\nFinal Results on {args.dataset}:")
    for k in k_values:
        pass_accuracy = pass_at_k_totals[k] / len(problems)
        maj_accuracy = maj_at_k_totals[k] / len(problems)
        print(f"Pass@{k}: {pass_at_k_totals[k]}/{len(problems)} = {pass_accuracy:.1%}")
        print(f"Maj@{k}: {maj_at_k_totals[k]}/{len(problems)} = {maj_accuracy:.1%}")
        print()
    
    if args.save_results:
        output_file = os.path.join(args.checkpoint, f"{args.dataset}_results.json")
        final_results = {
            "checkpoint": args.checkpoint,
            "dataset": args.dataset,
            "num_problems": len(problems),
            "num_samples": args.num_samples,
            "batch_size": args.batch_size,
            "model_type": "hybrid" if is_hybrid else "standard",
            "sampling_params": {
                "temperature": args.temperature,
                "top_k": args.top_k,
                "top_p": args.top_p,
                "seed": args.seed,
                "sampler_type": type(sampler).__name__
            },
            "pass_at_k": {k: pass_at_k_totals[k] / len(problems) for k in k_values},
            "maj_at_k": {k: maj_at_k_totals[k] / len(problems) for k in k_values},
            "detailed_results": all_results
        }
        
        with open(output_file, "w") as f:
            json.dump(final_results, f, indent=2)
        
        print(f"Detailed results saved to: {output_file}")
    
    # Clean up wandb
    if wandb_run:
        wandb_run.finish()


if __name__ == "__main__":
    main() 
