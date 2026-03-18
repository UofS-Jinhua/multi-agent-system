from typing import Dict, List


def build_retrieval_context(question: str, examples: List[Dict], max_examples_chars: int) -> str:
    """Create a compact user prompt with optional retrieved domain examples."""
    if not examples:
        return question

    chunks = []
    total_chars = 0
    for idx, item in enumerate(examples, start=1):
        block = (
            f"Example {idx} (similarity={item['score']:.2f}, source={item.get('source', 'local_agent')}):\n"
            f"Q: {item['question']}\n"
            f"A: {item['answer']}\n"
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
