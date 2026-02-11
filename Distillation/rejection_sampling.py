"""
Rejection Sampling for Reasoning Distillation
==============================================
Uses the Qwen3-30B teacher model to generate chain-of-thought reasoning
for each math problem, then selects the best response via rejection sampling.

The output is a distillation dataset with <think>...</think> reasoning traces
that can be used to fine-tune the smaller Qwen3-8B student model.

Usage:
    1. Start the 30B teacher model server:
       python server_llamacpp.py --model models/Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf --port 8000

    2. Run rejection sampling:
       python rejection_sampling.py --input math_data.jsonl --output math_distilled.jsonl

    3. Use math_distilled.jsonl to fine-tune the 8B student model.
"""

import json
import re
import argparse
import time
import os
import random
import logging
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class SamplingConfig:
    """Configuration for the rejection sampling pipeline."""
    # Teacher model server
    teacher_url: str = "http://localhost:8000"
    model_name: str = "Qwen3-30B-A3B-Instruct-2507-Q4_K_M"

    # Sampling parameters
    n_samples: int = 4            # Number of candidate responses per question
    temperature: float = 0.7      # Sampling temperature (higher = more diverse)
    top_p: float = 0.9
    top_k: int = 40
    max_tokens: int = 8192       # Max tokens per response

    # Selection criteria
    min_thinking_length: int = 50   # Minimum chars in <think> block
    max_thinking_length: int = 4096 # Maximum chars in <think> block (avoid runaway)

    # Verification
    verify_answers: bool = True    # Whether to verify the final numerical answer

    # Parallelism & retry
    max_workers: int = 1           # Parallel requests (keep 1 for single-GPU server)
    max_retries: int = 3           # Retries on API failure
    retry_delay: float = 2.0      # Seconds between retries

    # IO
    input_file: str = "math_data.jsonl"
    output_file: str = "math_distilled.jsonl"
    failed_file: str = "math_failed.jsonl"
    checkpoint_every: int = 50     # Save progress every N samples
    resume: bool = True            # Resume from existing output file


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Teacher Model Client
# ---------------------------------------------------------------------------

class TeacherClient:
    """Client to interact with the 30B teacher model server."""

    def __init__(self, config: SamplingConfig):
        self.config = config
        self.session = requests.Session()
        self.base_url = config.teacher_url.rstrip("/")

    def health_check(self) -> bool:
        """Check if the teacher model server is healthy."""
        try:
            resp = self.session.get(f"{self.base_url}/health", timeout=10)
            data = resp.json()
            return data.get("status") == "healthy"
        except Exception as e:
            log.error(f"Health check failed: {e}")
            return False

    def generate(
        self,
        question: str,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> Optional[str]:
        """
        Send a math question to the teacher model and get a response
        with chain-of-thought reasoning.
        """
        system_prompt = (
            "You are an expert math tutor. You MUST show your step-by-step reasoning.\n\n"
            "MANDATORY FORMAT:\n"
            "1. Start with <think>\n"
            "2. Write your detailed reasoning step-by-step\n"
            "3. End with </think>\n"
            "4. Then write the final answer with #### <number> at the end\n\n"
            "Do NOT skip the <think> tags. Always include them."
        )

        # Few-shot examples to enforce the format
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": "If Sarah has 12 cookies and gives 5 to her friend, how many cookies does she have left?"},
            {"role": "assistant", "content": "<think>\nLet me solve this step by step:\n1. Sarah starts with 12 cookies\n2. She gives away 5 cookies  \n3. Calculate: 12 - 5 = 7\n4. Sarah has 7 cookies left\n</think>\n\nSarah has 12 - 5 = <<12-5=7>>7 cookies left.\n#### 7"},
            {"role": "user", "content": "A store has 48 apples. They sell half of them. How many apples are left?"},
            {"role": "assistant", "content": "<think>\nBreaking this down:\n1. Start with 48 apples\n2. Sell half means divide by 2\n3. Calculate: 48 / 2 = 24\n4. So 24 apples remain\n</think>\n\nThe store sold 48/2 = <<48/2=24>>24 apples.\nThey have 24 apples left.\n#### 24"},
            {"role": "user", "content": question},
        ]

        payload = {
            "model": self.config.model_name,
            "messages": [{"role": m["role"], "content": m["content"]} for m in messages],
            "max_tokens": max_tokens or self.config.max_tokens,
            "temperature": temperature or self.config.temperature,
            "top_p": self.config.top_p,
            "top_k": self.config.top_k,
            "stream": False,
        }

        for attempt in range(1, self.config.max_retries + 1):
            try:
                resp = self.session.post(
                    f"{self.base_url}/v1/chat/completions",
                    json=payload,
                    timeout=120,
                )
                resp.raise_for_status()
                data = resp.json()
                content = data["choices"][0]["message"]["content"]
                return content
            except requests.exceptions.Timeout:
                log.warning(f"  Timeout on attempt {attempt}/{self.config.max_retries}")
            except requests.exceptions.ConnectionError:
                log.warning(f"  Connection error on attempt {attempt}/{self.config.max_retries}")
            except Exception as e:
                log.warning(f"  Error on attempt {attempt}/{self.config.max_retries}: {e}")

            if attempt < self.config.max_retries:
                time.sleep(self.config.retry_delay * attempt)

        return None

    def generate_n_samples(self, question: str, n: int) -> List[str]:
        """Generate n candidate responses for a question."""
        responses = []
        for i in range(n):
            # Slightly vary temperature across samples for diversity
            temp = self.config.temperature + random.uniform(-0.1, 0.15)
            temp = max(0.3, min(1.0, temp))  # Clamp
            resp = self.generate(question, temperature=temp)
            if resp:
                responses.append(resp)
        return responses


# ---------------------------------------------------------------------------
# Response Parsing & Scoring
# ---------------------------------------------------------------------------

def extract_thinking(response: str) -> Optional[str]:
    """
    Extract the reasoning/thinking from a response.
    1. Try to find <think>...</think> tags first
    2. If no tags, extract the reasoning part before #### answer
    3. Treat the whole response as thinking if it has step-by-step reasoning
    """
    # Try explicit <think> tags first
    pattern = r"<think>(.*?)</think>"
    match = re.search(pattern, response, re.DOTALL)
    if match:
        return match.group(1).strip()
    
    # If no tags, extract everything before the #### final answer
    # This captures natural chain-of-thought reasoning
    parts = re.split(r"####", response)
    if len(parts) > 1:
        reasoning = parts[0].strip()
        # Only consider it thinking if it has some substance (multi-line or calculations)
        if len(reasoning) > 50 or re.search(r'[\d]+\s*[=\+\-\*/]', reasoning):
            return reasoning
    
    # Fallback: if the response has step-by-step indicators, treat whole thing as thinking
    if re.search(r'(step\s*\d|first|then|next|so|therefore|let)', response, re.IGNORECASE):
        # Remove the #### line at the end
        clean = re.sub(r'\s*####\s*[\d,.\-]+\s*$', '', response).strip()
        if len(clean) > 50:
            return clean
    
    return None


def extract_final_answer(response: str) -> Optional[str]:
    """
    Extract the final numerical answer. Supports formats like:
      - #### 42
      - The answer is 42
      - **42**
    """
    # Try #### format first (GSM8K style)
    match = re.search(r"####\s*([\d,.\-]+)", response)
    if match:
        return match.group(1).replace(",", "").strip()

    # Try "answer is X" pattern
    match = re.search(r"(?:the\s+)?answer\s+is\s*[:\s]*([\d,.\-]+)", response, re.IGNORECASE)
    if match:
        return match.group(1).replace(",", "").strip()

    # Try to find the last number after thinking block
    after_think = re.split(r"</think>", response, flags=re.IGNORECASE)
    if len(after_think) > 1:
        numbers = re.findall(r"([\d,]+\.?\d*)", after_think[-1])
        if numbers:
            return numbers[-1].replace(",", "").strip()

    return None


def extract_ground_truth(assistant_content: str) -> Optional[str]:
    """Extract ground truth answer from the original dataset's assistant response."""
    match = re.search(r"####\s*([\d,.\-]+)", assistant_content)
    if match:
        return match.group(1).replace(",", "").strip()
    return None


def answers_match(predicted: str, ground_truth: str) -> bool:
    """Check if predicted answer matches ground truth (numerically)."""
    try:
        pred_val = float(predicted)
        gt_val = float(ground_truth)
        return abs(pred_val - gt_val) < 1e-6
    except (ValueError, TypeError):
        return predicted.strip() == ground_truth.strip()


def score_response(
    response: str,
    ground_truth: Optional[str],
    config: SamplingConfig,
) -> Tuple[float, Dict]:
    """
    Score a candidate response. Higher = better.

    Scoring criteria:
      1. Correctness: Does the final answer match ground truth? (+10)
      2. Has thinking block? (+3)
      3. Thinking quality: length, step count, mathematical expressions (+0-5)
      4. Penalties: too short/long thinking, missing answer, etc.

    Returns (score, metadata_dict).
    """
    score = 0.0
    meta = {
        "has_thinking": False,
        "thinking_length": 0,
        "step_count": 0,
        "answer_correct": None,
        "predicted_answer": None,
        "has_final_answer": False,
    }

    # --- Thinking block ---
    thinking = extract_thinking(response)
    if thinking:
        meta["has_thinking"] = True
        meta["thinking_length"] = len(thinking)
        score += 3.0

        # Step count (lines that show reasoning steps)
        step_markers = re.findall(
            r"(?:step\s*\d|first|second|third|then|next|so|therefore|thus|finally|now|let)",
            thinking,
            re.IGNORECASE,
        )
        meta["step_count"] = len(step_markers)

        # Reward multi-step reasoning
        if meta["step_count"] >= 2:
            score += min(meta["step_count"] * 0.5, 3.0)

        # Reward mathematical expressions
        math_expressions = re.findall(r"[\d]+\s*[\+\-\*\/\=]\s*[\d]+", thinking)
        score += min(len(math_expressions) * 0.3, 2.0)

        # Penalize too short or too long
        if meta["thinking_length"] < config.min_thinking_length:
            score -= 2.0
        if meta["thinking_length"] > config.max_thinking_length:
            score -= 1.0
    else:
        score -= 5.0  # Strong penalty for missing thinking

    # --- Final answer ---
    predicted = extract_final_answer(response)
    meta["predicted_answer"] = predicted

    if predicted:
        meta["has_final_answer"] = True
        score += 1.0

        # Correctness check
        if ground_truth:
            if answers_match(predicted, ground_truth):
                meta["answer_correct"] = True
                score += 10.0  # Large bonus for correct answer
            else:
                meta["answer_correct"] = False
                score -= 3.0   # Penalty for wrong answer
    else:
        score -= 2.0  # Penalty for no extractable answer

    return score, meta


# ---------------------------------------------------------------------------
# Rejection Sampling Core
# ---------------------------------------------------------------------------

def select_best_response(
    responses: List[str],
    ground_truth: Optional[str],
    config: SamplingConfig,
) -> Optional[Tuple[str, float, Dict]]:
    """
    Apply rejection sampling: score all candidates and pick the best one.
    Returns (best_response, best_score, best_metadata) or None.
    """
    if not responses:
        return None

    scored = []
    for resp in responses:
        s, meta = score_response(resp, ground_truth, config)
        scored.append((resp, s, meta))

    # Sort by score descending
    scored.sort(key=lambda x: x[1], reverse=True)

    best_resp, best_score, best_meta = scored[0]

    # Reject if best candidate doesn't meet minimum bar
    if not best_meta["has_thinking"]:
        # Allow responses without think tags if they have correct answer
        if best_meta["answer_correct"] is True:
            log.debug("  Accepted: no thinking block but answer is correct")
        else:
            log.debug("  Rejected: no thinking block and answer incorrect/missing")
            return None
    
    if best_meta["answer_correct"] is False and config.verify_answers:
        # If verification is on and answer is wrong, still include but flag it
        log.debug("  Warning: best candidate has wrong answer")

    return best_resp, best_score, best_meta


def format_distilled_sample(
    question: str,
    teacher_response: str,
    original_answer: str,
) -> Dict:
    """
    Format the distilled sample for fine-tuning.
    
    Ensures the response has <think>...</think> tags for consistent training data.
    If the model didn't generate tags, we wrap the reasoning ourselves.
    """
    # Check if response already has <think> tags
    if "<think>" in teacher_response:
        formatted_response = teacher_response
    else:
        # Extract reasoning and answer parts
        thinking = extract_thinking(teacher_response)
        answer_match = re.search(r"####\s*([\d,.\-]+)", teacher_response)
        
        if thinking and answer_match:
            # Wrap the reasoning in <think> tags
            # Keep the #### answer format after the thinking
            answer_line = f"#### {answer_match.group(1)}"
            # Get any text between thinking and answer
            remaining = teacher_response[len(thinking):].strip()
            remaining = re.sub(r'####\s*[\d,.\-]+\s*$', '', remaining).strip()
            
            if remaining:
                formatted_response = f"<think>\n{thinking}\n</think>\n\n{remaining}\n{answer_line}"
            else:
                formatted_response = f"<think>\n{thinking}\n</think>\n\n{answer_line}"
        else:
            # Can't parse properly, keep original
            formatted_response = teacher_response
    
    return {
        "messages": [
            {"role": "user", "content": question},
            {"role": "assistant", "content": formatted_response},
        ]
    }


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

class RejectionSamplingPipeline:
    """Main pipeline orchestrating the rejection sampling process."""

    def __init__(self, config: SamplingConfig):
        self.config = config
        self.client = TeacherClient(config)
        self.stats = {
            "total": 0,
            "processed": 0,
            "accepted": 0,
            "rejected": 0,
            "correct_answers": 0,
            "wrong_answers": 0,
            "skipped_existing": 0,
            "api_failures": 0,
            "avg_score": 0.0,
            "total_score": 0.0,
        }

    def load_dataset(self) -> List[Dict]:
        """Load the input math dataset."""
        samples = []
        with open(self.config.input_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    samples.append(json.loads(line))
        log.info(f"Loaded {len(samples)} samples from {self.config.input_file}")
        return samples

    def load_existing_outputs(self) -> set:
        """Load already-processed questions for resume functionality."""
        processed = set()
        if self.config.resume and os.path.exists(self.config.output_file):
            with open(self.config.output_file, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        data = json.loads(line)
                        question = data["messages"][0]["content"]
                        processed.add(question)
            log.info(f"Found {len(processed)} already-processed samples (resuming)")
        return processed

    def process_sample(self, sample: Dict, idx: int) -> Optional[Dict]:
        """Process a single sample through rejection sampling."""
        messages = sample["messages"]

        # Extract question and ground truth
        question = None
        ground_truth_response = None
        for msg in messages:
            if msg["role"] == "user":
                question = msg["content"]
            elif msg["role"] == "assistant":
                ground_truth_response = msg["content"]

        if not question:
            log.warning(f"  Sample {idx}: no user message found, skipping")
            return None

        ground_truth = extract_ground_truth(ground_truth_response) if ground_truth_response else None

        log.info(f"  [{idx}] Question: {question[:80]}...")
        if ground_truth:
            log.info(f"  [{idx}] Ground truth answer: {ground_truth}")

        # Generate multiple candidate responses
        candidates = self.client.generate_n_samples(question, self.config.n_samples)

        if not candidates:
            log.warning(f"  [{idx}] No valid responses from teacher model")
            self.stats["api_failures"] += 1
            return None

        log.info(f"  [{idx}] Generated {len(candidates)} candidates")

        # Apply rejection sampling
        result = select_best_response(candidates, ground_truth, self.config)

        if result is None:
            log.warning(f"  [{idx}] All candidates rejected")
            self.stats["rejected"] += 1
            return None

        best_response, best_score, best_meta = result
        self.stats["accepted"] += 1
        self.stats["total_score"] += best_score

        if best_meta["answer_correct"]:
            self.stats["correct_answers"] += 1
        elif best_meta["answer_correct"] is False:
            self.stats["wrong_answers"] += 1

        log.info(
            f"  [{idx}] Selected (score={best_score:.1f}, "
            f"correct={best_meta['answer_correct']}, "
            f"think_len={best_meta['thinking_length']}, "
            f"steps={best_meta['step_count']})"
        )

        # Format for output
        distilled = format_distilled_sample(
            question, best_response, ground_truth_response
        )
        distilled["_meta"] = {
            "score": best_score,
            "answer_correct": best_meta["answer_correct"],
            "predicted_answer": best_meta["predicted_answer"],
            "ground_truth": ground_truth,
            "thinking_length": best_meta["thinking_length"],
            "step_count": best_meta["step_count"],
            "n_candidates": len(candidates),
        }

        return distilled

    def run(self):
        """Run the full rejection sampling pipeline."""
        log.info("=" * 60)
        log.info("Rejection Sampling for Reasoning Distillation")
        log.info("=" * 60)
        log.info(f"Teacher model: {self.config.teacher_url}")
        log.info(f"Samples per question: {self.config.n_samples}")
        log.info(f"Temperature: {self.config.temperature}")
        log.info(f"Input: {self.config.input_file}")
        log.info(f"Output: {self.config.output_file}")
        log.info("")

        # Health check
        if not self.client.health_check():
            log.error(
                "Teacher model server is not healthy!\n"
                "Start it with:\n"
                "  python server_llamacpp.py "
                "--model models/Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf --port 8000"
            )
            return

        log.info("Teacher model server is healthy")

        # Load data
        samples = self.load_dataset()
        processed_questions = self.load_existing_outputs()
        self.stats["total"] = len(samples)
        self.stats["skipped_existing"] = len(processed_questions)

        # Open output files
        out_f = open(self.config.output_file, "a", encoding="utf-8")
        failed_f = open(self.config.failed_file, "a", encoding="utf-8")

        try:
            for idx, sample in enumerate(samples, start=1):
                question = None
                for msg in sample["messages"]:
                    if msg["role"] == "user":
                        question = msg["content"]
                        break

                # Skip if already processed (resume)
                if question and question in processed_questions:
                    continue

                self.stats["processed"] += 1

                log.info(f"\n--- Processing sample {idx}/{len(samples)} ---")
                start_time = time.time()

                result = self.process_sample(sample, idx)
                elapsed = time.time() - start_time

                if result:
                    out_f.write(json.dumps(result, ensure_ascii=False) + "\n")
                    log.info(f"  [{idx}] Saved ({elapsed:.1f}s)")
                else:
                    # Write failed samples for later retry
                    failed_f.write(json.dumps(sample, ensure_ascii=False) + "\n")
                    log.info(f"  [{idx}] Failed ({elapsed:.1f}s)")

                # Checkpoint
                if self.stats["processed"] % self.config.checkpoint_every == 0:
                    out_f.flush()
                    failed_f.flush()
                    self._print_progress()

        except KeyboardInterrupt:
            log.info("\n\nInterrupted by user. Progress saved.")
        finally:
            out_f.close()
            failed_f.close()

        self._print_summary()

    def _print_progress(self):
        """Print current progress statistics."""
        s = self.stats
        accepted = s["accepted"]
        processed = s["processed"]
        avg_score = s["total_score"] / accepted if accepted > 0 else 0

        log.info(
            f"\n  Progress: {processed}/{s['total']} | "
            f"Accepted: {accepted} ({100*accepted/max(processed,1):.1f}%) | "
            f"Correct: {s['correct_answers']} | "
            f"Wrong: {s['wrong_answers']} | "
            f"Avg Score: {avg_score:.1f}"
        )

    def _print_summary(self):
        """Print final summary."""
        s = self.stats
        accepted = s["accepted"]
        processed = s["processed"]
        avg_score = s["total_score"] / accepted if accepted > 0 else 0

        log.info("\n" + "=" * 60)
        log.info("REJECTION SAMPLING COMPLETE")
        log.info("=" * 60)
        log.info(f"Total samples in dataset:   {s['total']}")
        log.info(f"Skipped (already done):     {s['skipped_existing']}")
        log.info(f"Processed this run:         {processed}")
        log.info(f"Accepted:                   {accepted} ({100*accepted/max(processed,1):.1f}%)")
        log.info(f"Rejected (no good answer):  {s['rejected']}")
        log.info(f"API failures:               {s['api_failures']}")
        log.info(f"Correct answers:            {s['correct_answers']} ({100*s['correct_answers']/max(accepted,1):.1f}%)")
        log.info(f"Wrong answers:              {s['wrong_answers']}")
        log.info(f"Average score:              {avg_score:.2f}")
        log.info(f"Output saved to:            {self.config.output_file}")
        log.info(f"Failed samples saved to:    {self.config.failed_file}")
        log.info("=" * 60)


# ---------------------------------------------------------------------------
# Post-processing utility
# ---------------------------------------------------------------------------

def clean_distilled_dataset(input_path: str, output_path: str, correct_only: bool = True):
    """
    Post-process the distilled dataset:
      - Remove _meta fields (keep only messages)
      - Optionally keep only samples with correct answers

    Args:
        input_path: Path to the raw distilled JSONL file
        output_path: Path for the cleaned output
        correct_only: If True, only keep samples where the answer is correct
    """
    kept, total = 0, 0
    with open(input_path, "r", encoding="utf-8") as fin, \
         open(output_path, "w", encoding="utf-8") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            data = json.loads(line)
            total += 1

            meta = data.pop("_meta", {})

            if correct_only and meta.get("answer_correct") is not True:
                continue

            fout.write(json.dumps(data, ensure_ascii=False) + "\n")
            kept += 1

    log.info(f"Cleaned dataset: {kept}/{total} samples kept -> {output_path}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Rejection Sampling for Math Reasoning Distillation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Start teacher model first:
  python server_llamacpp.py --model models/Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf --port 8000

  # Run rejection sampling (default settings):
  python rejection_sampling.py

  # Custom settings:
  python rejection_sampling.py --n-samples 8 --temperature 0.8 --teacher-url http://localhost:8000

  # Clean the output (keep only correct answers):
  python rejection_sampling.py --clean --input math_distilled.jsonl --output math_distilled_clean.jsonl
        """,
    )

    parser.add_argument("--input", type=str, default="math_data.jsonl",
                        help="Input JSONL file with math problems")
    parser.add_argument("--output", type=str, default="math_distilled.jsonl",
                        help="Output JSONL file for distilled data")
    parser.add_argument("--teacher-url", type=str, default="http://localhost:8000",
                        help="URL of the teacher model server")
    parser.add_argument("--n-samples", type=int, default=4,
                        help="Number of candidate responses per question")
    parser.add_argument("--temperature", type=float, default=0.7,
                        help="Sampling temperature")
    parser.add_argument("--max-tokens", type=int, default=2048,
                        help="Max tokens per response")
    parser.add_argument("--max-workers", type=int, default=1,
                        help="Parallel workers (keep 1 for single-GPU)")
    parser.add_argument("--no-resume", action="store_true",
                        help="Don't resume from existing output")
    parser.add_argument("--no-verify", action="store_true",
                        help="Don't verify answers against ground truth")
    parser.add_argument("--checkpoint-every", type=int, default=50,
                        help="Save progress every N samples")

    # Post-processing mode
    parser.add_argument("--clean", action="store_true",
                        help="Post-process: clean distilled dataset")
    parser.add_argument("--keep-all", action="store_true",
                        help="When cleaning, keep all samples (not just correct)")

    args = parser.parse_args()

    # Post-processing mode
    if args.clean:
        clean_distilled_dataset(
            args.input,
            args.output,
            correct_only=not args.keep_all,
        )
        return

    # Build config
    config = SamplingConfig(
        teacher_url=args.teacher_url,
        n_samples=args.n_samples,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        max_workers=args.max_workers,
        input_file=args.input,
        output_file=args.output,
        verify_answers=not args.no_verify,
        resume=not args.no_resume,
        checkpoint_every=args.checkpoint_every,
    )

    # Run pipeline
    pipeline = RejectionSamplingPipeline(config)
    pipeline.run()


if __name__ == "__main__":
    main()
