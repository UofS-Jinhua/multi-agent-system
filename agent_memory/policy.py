from typing import Dict, List


def should_use_retrieval(results: List[Dict], min_similarity: float) -> bool:
    """Choose retrieval only when the best match is strong enough."""
    if not results:
        return False
    return float(results[0].get("score", 0.0)) >= min_similarity
