import sys
import argparse
import torch
import numpy as np
from tqdm import tqdm

sys.path.append("/n/home01/mkulkarni/projects/M1/pretraining/inference")
sys.path.append("/n/home01/mkulkarni/projects/M1")
from math_inference import load_olmo_model, load_math_dataset, create_sampler, set_seed, generate_answers
from math_verifier import get_llm_answer
from math_verify import parse, verify

import wandb

WAIT_PROMPTS = [
    "Wait, let me reconsider. ",
    "Actually, let me double-check. ",
    "Hmm, let me think more carefully. ",
    "Wait, I should verify this. "
]

def prRed(s): print(f"\033[91m{s}\033[00m")
def prGreen(s): print(f"\033[92m{s}\033[00m")
def prYellow(s): print(f"\033[93m{s}\033[00m")

def evaluate_answer(generated_answer: str, correct_answer: str) -> bool:
    """Evaluate answer using math_verify integration."""
    try:
        pred, _ = get_llm_answer(generated_answer)
        gt = parse(correct_answer)
        return verify(gt, pred), pred, gt
    except:
        return False


def generate_wait_problems_batched(model, tokenizer, problems: list, num_waits: int = 1, batch_size: int = 16, sampler=None):
    """
    Batch the sequential steps: maintains exact sequential semantics with batching benefits.
    """
    num_problems = len(problems)
    questions = [q for q, a in problems]
    answers = [a for q, a in problems]

    # Step 1: Batch generate initial thinking for all problems
    print(f"Step 1: Generating initial thinking for {num_problems} problems...")
    current_responses = []
    thinking_tokens_used = []

    for i in tqdm(range(0, num_problems, batch_size), desc="Initial thinking"):
        batch_questions = questions[i:i+batch_size]
        batch_responses = generate_answers(model, tokenizer, batch_questions, max_steps=256, sampler=sampler)

        for j, response in enumerate(batch_responses):
            # Combine question + generated thinking
            full_response = batch_questions[j] + response
            current_responses.append(full_response)
            thinking_tokens_used.append(len(tokenizer.encode(response)))

    # Step 2: For each wait round, batch generate continuations
    waits_applied = [0] * num_problems

    for wait_round in range(num_waits):
        print(f"Step 2.{wait_round+1}: Applying wait intervention {wait_round+1}/{num_waits}...")

        # Prepare wait prompts for all problems
        wait_prompts = []
        wait_text = WAIT_PROMPTS[wait_round % len(WAIT_PROMPTS)]

        for response in current_responses:
            wait_prompt = response.replace("</think>", " ") + f"\n\n{wait_text}"
            wait_prompts.append(wait_prompt)

        # Batch generate continuations
        new_responses = []
        for i in tqdm(range(0, num_problems, batch_size), desc=f"Wait {wait_round+1}"):
            batch_prompts = wait_prompts[i:i+batch_size]
            batch_continuations = generate_answers(model, tokenizer, batch_prompts, max_steps=256, sampler=sampler)

            for j, continuation in enumerate(batch_continuations):
                # Combine wait prompt + continuation
                full_response = batch_prompts[j] + continuation
                new_responses.append(full_response)

                # Update token counts
                prob_idx = i + j
                additional_tokens = len(tokenizer.encode(continuation))
                thinking_tokens_used[prob_idx] += additional_tokens
                waits_applied[prob_idx] += 1

        current_responses = new_responses
        torch.cuda.empty_cache()

    # Step 3: Batch generate final answers
    print(f"Step 3: Generating final answers for {num_problems} problems...")
    final_prompts = []

    for response in current_responses:
        if "</think>" in response:
            final_prompt = response + "\n\n"
        else:
            final_prompt = response + "\n\n</think>\n\n"
        final_prompts.append(final_prompt)

    final_responses = []
    for i in tqdm(range(0, num_problems, batch_size), desc="Final answers"):
        batch_prompts = final_prompts[i:i+batch_size]
        batch_finals = generate_answers(model, tokenizer, batch_prompts, max_steps=256, sampler=sampler)

        for j, final_answer in enumerate(batch_finals):
            # Combine final prompt + answer
            complete_response = batch_prompts[j] + final_answer
            final_responses.append(complete_response)

    # Package results
    results = []
    for i in range(num_problems):
        final_answer_tokens = len(tokenizer.encode(final_responses[i].split(final_prompts[i])[-1]))
        total_tokens = thinking_tokens_used[i] + final_answer_tokens

        results.append({
            "question": questions[i],
            "correct_answer": answers[i],
            "thinking_chain": current_responses[i],
            "final_response": final_responses[i],
            "thinking_tokens": thinking_tokens_used[i],
            "waits_applied": waits_applied[i],
            "target_waits": num_waits,
            "total_tokens": total_tokens
        })

    torch.cuda.empty_cache()
    return results

def s1k_generate(model, tokenizer, prompt: str, num_waits: int = 1, max_thinking_tokens: int = 512, sampler=None):
    """
    Single problem generation - kept for compatibility but not used in main loop.
    """
    # This function is kept for compatibility but the main loop now uses batched version
    single_problem = [(prompt, "")]  # dummy answer
    result = generate_wait_problems_batched(model, tokenizer, single_problem, num_waits, 1, sampler)[0]
    return result


def main():
    parser = argparse.ArgumentParser(description="Run S1K sequential scaling on OLMo models")
    parser.add_argument("--checkpoint_path", required=True, help="Path to model checkpoint")
    parser.add_argument("--wait_counts", nargs="+", type=int, default=[0, 1, 2, 4, 8],
                       help="Number of wait interventions to test (1x, 2x, 4x, 8x)")
    parser.add_argument("--num_samples", type=int, default=1, help="Number of samples per budget")
    parser.add_argument("--temperature", type=float, default=0.0, help="Temperature")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--dataset", default="gsm8k", choices=["gsm8k", "math"], help="Dataset")
    parser.add_argument("--num_problems", type=int, default=None, help="Number of problems to test")
    parser.add_argument("--wandb", action="store_true", help="Enable wandb logging")
    parser.add_argument("--batch_size", type=int, default=64, help="Batch size for faster processing")
    parser.add_argument("--run_id", required=True, help="WandB run ID")
    parser.add_argument("--run_name", required=True, help="WandB run name")
    parser.add_argument("--project", required="olmo-debug", help="WandB project name")
    parser.add_argument("--entity", required="m2kulkarni-research", help="WandB entity name")

    args = parser.parse_args()

    # Set seed
    set_seed(args.seed)
    print(f"Random seed: {args.seed}")

    # Initialize wandb if requested
    wandb_run = None
    if args.wandb:
        wandb_run = wandb.init(
            project=args.project,
            entity=args.entity,
            id=args.run_id,
            name=args.run_name,
            resume="allow",
            config=vars(args)
        )

    # Load model and data
    print(f"Loading model from: {args.checkpoint_path}")
    model, tokenizer, is_hybrid = load_olmo_model(args.checkpoint_path)
    problems = load_math_dataset(args.dataset)

    if args.num_problems:
        problems = problems[:args.num_problems]

    print(f"Loaded {len(problems)} problems from {args.dataset}")
    print(f"Model type: {'Hybrid' if is_hybrid else 'Standard'}")
    print(f"Wait counts to test: {args.wait_counts}")

    # Create sampler
    sampler = create_sampler(temperature=args.temperature) if args.temperature > 0 else create_sampler()
    print(f"Sampler: {type(sampler).__name__} (temp={args.temperature})")

    # Run inference for each wait count using batched sequential generation
    results = {}

    for wait_count in args.wait_counts:
        print(f"\n=== Testing {wait_count} waits with batched generation ===")

        # Use batched sequential generation
        wait_results = generate_wait_problems_batched(
            model=model,
            tokenizer=tokenizer,
            problems=problems,
            num_waits=wait_count,
            batch_size=args.batch_size,
            sampler=sampler
        )

        # Evaluate results and collect statistics
        processed_results = []
        correct_count = 0
        total_tokens = 0

        for i, result in enumerate(wait_results):
            is_correct, predicted, actual = evaluate_answer(result["final_response"], result["correct_answer"])

            processed_result = {
                "question": result["question"],
                "correct_answer": result["correct_answer"],
                "result": result,
                "is_correct": is_correct,
                "predicted": predicted,
                "actual": actual
            }
            processed_results.append(processed_result)

            if is_correct:
                correct_count += 1
            total_tokens += result["total_tokens"]

            # Show detailed output for first few problems
            if i < 10:
                prRed(f"\n--- Problem {i + 1} ({wait_count} waits) ---")
                prRed(f"Question: {result['question']}")
                prRed(f"\nTHINKING CHAIN:")
                print(result['thinking_chain'])
                prGreen(f"\nFINAL RESPONSE:")
                print(result['final_response'])
                prYellow(f"\nCorrect Answer: {result['correct_answer']}")
                print(f"Is Correct: {is_correct}")
                print(f'Predicted: {predicted}, Actual: {actual}')
                print(f"Thinking tokens used: {result['thinking_tokens']}")
                print(f"Waits applied: {result['waits_applied']}/{result['target_waits']}")
                print("-" * 80)

            # Log to wandb
            if wandb_run:
                wandb_run.log({
                    f"problem_{i}_waits_{wait_count}_accuracy": float(is_correct),
                    f"problem_{i}_waits_{wait_count}_tokens": result["total_tokens"],
                    "problem_idx": i,
                    "wait_count": wait_count
                })

        # Calculate and display summary for this wait count
        accuracy = correct_count / len(processed_results)
        avg_tokens = total_tokens / len(processed_results)

        results[wait_count] = {
            "accuracy": accuracy,
            "correct_count": correct_count,
            "total_problems": len(processed_results),
            "avg_tokens": avg_tokens,
            "results": processed_results
        }

        print(f"\nWait count {wait_count}: {correct_count}/{len(processed_results)} = {accuracy:.1%} [{avg_tokens:.0f} avg tokens]")

        # Log summary to wandb
        if wandb_run:
            wandb_run.log({
                f"accuracy_waits_{wait_count}": accuracy,
                f"avg_tokens_waits_{wait_count}": avg_tokens,
                "wait_count": wait_count
            })

    # Calculate and print final summary
    print(f"\n=== Wait Scaling Results on {args.dataset} ===")
    print("Wait Count -> Accuracy (Avg Tokens)")
    print("-" * 40)

    wait_summary = {}
    for wait_count in args.wait_counts:
        if wait_count in results:
            wait_data = results[wait_count]
            wait_summary[wait_count] = wait_data
            print(f"{wait_count:2d} waits -> {wait_data['accuracy']:.1%} ({wait_data['correct_count']}/{wait_data['total_problems']}) [{wait_data['avg_tokens']:.0f} tokens]")

    # Show scaling trend
    print("\n=== Scaling Analysis ===")
    for i, wait_count in enumerate(args.wait_counts[1:], 1):
        prev_wait = args.wait_counts[i-1]
        if wait_count in wait_summary and prev_wait in wait_summary:
            curr_acc = wait_summary[wait_count]["accuracy"]
            prev_acc = wait_summary[prev_wait]["accuracy"]
            acc_change = curr_acc - prev_acc
            token_change = wait_summary[wait_count]["avg_tokens"] - wait_summary[prev_wait]["avg_tokens"]

            print(f"{prev_wait} -> {wait_count} waits: {acc_change:+.1%} accuracy, {token_change:+.0f} tokens")

    # Cleanup
    if wandb_run:
        wandb_run.finish()

    print("\nBatched wait scaling inference completed!")
    print(f"\n=== FLOPS vs Accuracy Data ===")
    print("Wait Count | Accuracy | Avg Tokens | Relative FLOPS")
    print("-" * 55)
    baseline_tokens = wait_summary[args.wait_counts[0]]["avg_tokens"] if args.wait_counts else 1
    for wait_count in args.wait_counts:
        if wait_count in wait_summary:
            data = wait_summary[wait_count]
            relative_flops = data["avg_tokens"] / baseline_tokens
            print(f"{wait_count:10d} | {data['accuracy']:8.1%} | {data['avg_tokens']:10.0f} | {relative_flops:11.2f}x")


if __name__ == "__main__":
    main()
