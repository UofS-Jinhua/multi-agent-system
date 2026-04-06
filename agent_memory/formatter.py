import re
from typing import Dict, List


THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)


def has_unclosed_think_tag(text: str) -> bool:
    """Detect malformed reasoning tags, e.g., '<think>' without a matching '</think>'."""
    if not text:
        return False
    lowered = text.lower()
    return lowered.count("<think>") > lowered.count("</think>")


def is_retrieval_example_injectable(example: Dict) -> bool:
    """Reject examples with malformed think tags in either question or answer."""
    raw_question = str(example.get("question", ""))
    raw_answer = str(example.get("answer", ""))
    return not (has_unclosed_think_tag(raw_question) or has_unclosed_think_tag(raw_answer))


def sanitize_retrieval_text(text: str) -> str:
    """Remove model reasoning tags from retrieved records before prompt injection."""
    if not text:
        return ""

    cleaned = THINK_BLOCK_RE.sub("", text)
    cleaned = cleaned.replace("<think>", "").replace("</think>", "")
    return cleaned.strip()


def build_retrieval_context(
    question: str,
    examples: List[Dict],
    max_examples_chars: int,
    max_injected_examples: int,
) -> str:
    """Create a compact user prompt with optional retrieved domain examples."""
    if not examples:
        return question

    chunks = []
    total_chars = 0
    included_idx = 0
    for item in examples:
        if included_idx >= max_injected_examples:
            break
        if not is_retrieval_example_injectable(item):
            continue

        included_idx += 1
        sanitized_question = sanitize_retrieval_text(str(item.get("question", "")))
        sanitized_answer = sanitize_retrieval_text(str(item.get("answer", "")))
        block = (
            f"Example {included_idx} (similarity={item['score']:.2f}, source={item.get('source', 'local_agent')}):\n"
            f"Q: {sanitized_question}\n"
            f"A: {sanitized_answer}\n"
        )
        if total_chars + len(block) > max_examples_chars:
            break
        chunks.append(block)
        total_chars += len(block)

    if not chunks:
        return question

    return (
        "You are answering a new question. If helpful, use the reference examples below as hints, "
        "but do not copy mistakes blindly. Prioritize correctness for the current question.\n\n"
        "Reference examples:\n"
        + "\n".join(chunks)
        + "\nCurrent question:\n"
        + question
    )
