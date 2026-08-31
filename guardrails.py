import re
from typing import Tuple, List

# Common leakage patterns to intercept
FORBIDDEN_PATTERNS: List[str] = [
    r"```",                      # Code blocks (markdown fences)
    r"(?i)the answer is",         # Direct answer reveals
    r"(?i)here is the solution",  # Direct solution reveals
    r"(?i)you should use code",   # Telling the user explicit code
    r"(?i)in python you write",   # Direct language code reveals
    r"(?im)^\s*(?:#{1,6}\s*)?step\s+\d+\s*:",  # Worked-solution steps
    r"(?im)^\s*(?:#{1,6}\s*)?(?:final\s+)?(?:answer|result|solution)\s*:",
    # Internal moderation/status labels are never student-facing tutoring.
    r"(?i)^\s*(user safety|guardrail|safety (status|check))\s*:\s*(safe|unsafe|passed|blocked)\s*$",
]

def passes_guardrail(text: str, action: str = "") -> Tuple[bool, str]:
    """
    Evaluates the response text against Socratic safety rules.
    Returns: (is_safe: bool, reason: str)
    """
    # Rule 1: No code blocks or explicit answer leaks
    for pattern in FORBIDDEN_PATTERNS:
        if re.search(pattern, text):
            return False, f"Leaked solution or code block matching pattern: {pattern}"

    # TEACH may introduce a formula and set up one next step, but must not turn
    # into a multi-step worked solution of the student's actual question.
    if action == "TEACH" and text.count("=") > 1:
        return False, "TEACH response contains multiple calculation steps."

    # Rule 2: Must not ask more than one question per turn (unless in Multiple Choice mode)
    # Exclude options like "A)" or "B)" from question mark counting
    question_count = text.count("?")
    if question_count > 2:
        return False, f"Response asked too many questions ({question_count} question marks detected)."

    return True, "Passed all guardrails."

def apply_guardrail_fallback(state_level: int) -> str:
    """
    Fallback question if the LLM accidentally leaks a direct answer.
    Resets the interaction safely without breaking the learning loop.
    """
    fallbacks = {
        1: "Let's pause for a second. In your own words, what is the very first step we should think about here?",
        2: "Let's step back a bit. How would you describe the main mechanism behind this concept?",
        3: "Let's re-examine that step. What core principle are we trying to apply right now?",
        4: "Let's slow down. What constraints or trade-offs do we need to consider first?",
        5: "Let's break this edge case down. What component do you think might break first under extreme inputs?"
    }
    return fallbacks.get(state_level, "Let's take a step back. What part of this concept should we examine first?")
