from dataclasses import dataclass, field
from typing import List, Optional
from pydantic import BaseModel, Field


class TeachingAction:
    TEACH = "TEACH"
    ASK_DIAGNOSTIC = "ASK_DIAGNOSTIC"
    ASK_GUIDING_QUESTION = "ASK_GUIDING_QUESTION"
    ASK_STUDENT_TO_EXPLAIN = "ASK_STUDENT_TO_EXPLAIN"
    GIVE_HINT = "GIVE_HINT"
    ADDRESS_MISCONCEPTION = "ADDRESS_MISCONCEPTION"
    ASK_PREREQUISITE = "ASK_PREREQUISITE"
    ENCOURAGE = "ENCOURAGE"
    ADVANCE = "ADVANCE"


@dataclass
class SocraticSessionState:
    session_id: str
    original_query: str
    goal: str

    current_level: int = 1
    max_level: int = 5

    hint_level: int = 0

    consecutive_failures: int = 0
    consecutive_successes: int = 0

    level_1_drop_count: int = 0
    turn_index: int = 0

    current_concept: Optional[str] = None
    misconception: Optional[str] = None


@dataclass
class TutorContext:
    student_message: str
    student_attempt: str = ""

    rag_evidence: List[dict] = field(
        default_factory=list
    )

    memory: List[str] = field(
        default_factory=list
    )

    vision_observation: Optional[dict] = None


class PedagogicalDecision(BaseModel):
    assessment: str = Field(
        description="Brief diagnosis of the student's reasoning."
    )

    student_progressed: bool = Field(
        description="Whether the student's latest response shows meaningful progress."
    )

    action: str = Field(
        description=(
            "One of: TEACH, "
            "ASK_DIAGNOSTIC, "
            "ASK_GUIDING_QUESTION, "
            "ASK_STUDENT_TO_EXPLAIN, "
            "GIVE_HINT, "
            "ADDRESS_MISCONCEPTION, "
            "ASK_PREREQUISITE, "
            "ENCOURAGE, ADVANCE."
        )
    )

    target_concept: str = Field(
        description="The concept or reasoning step that should be targeted next."
    )

    misconception: Optional[str] = Field(
        default=None,
        description="The student's misconception if one is detected."
    )

    hint_level: int = Field(
        ge=0,
        le=3,
        description=(
            "Amount of assistance: "
            "0 none, 1 subtle, 2 moderate, 3 strong."
        )
    )


def build_engine_prompt(
    state: SocraticSessionState,
    context: TutorContext
) -> str:

    evidence = "\n\n".join(
        (
            f"SOURCE: {item.get('source', 'unknown')}\n"
            f"PAGE: {item.get('page', 'unknown')}\n"
            f"CHUNK: {item.get('id', 'unknown')}\n"
            f"TEXT: {item.get('text', '')}"
        )
        for item in context.rag_evidence
    )

    memory = "\n".join(
        f"- {item}"
        for item in context.memory
    )

    if not memory:
        memory = "- No relevant previous memory."

    vision = (
        str(context.vision_observation)
        if context.vision_observation
        else "No vision observation available."
    )

    return f"""
You are the decision layer of an adaptive Socratic STEM tutor.

Your job is to decide WHAT pedagogical action should happen next.

You are NOT the final response generator.

Do not write the student's final response.
Return only the structured pedagogical decision.

SESSION

Original question:
{state.original_query}

Learning goal:
{state.goal}

CURRENT STATE

Current level:
{state.current_level}/{state.max_level}

Current concept:
{state.current_concept or "Unknown"}

Previous misconception:
{state.misconception or "None identified"}

Hint level:
{state.hint_level}/3

Consecutive failures:
{state.consecutive_failures}

Consecutive successes:
{state.consecutive_successes}

Turn:
{state.turn_index}

STUDENT MESSAGE

{context.student_message}

STUDENT ATTEMPT

{context.student_attempt}

RELEVANT MEMORY

{memory}

VISION OBSERVATION

{vision}

VERIFIED CURRICULUM EVIDENCE

{evidence or "No curriculum evidence was retrieved."}

PEDAGOGICAL POLICY

1. First determine whether the student has enough prior knowledge
   for a meaningful question.

2. If the student explicitly says they know nothing, do not know
   the concept, have never learned it, are completely lost, or
   asks to start from the beginning:
   - action MUST be TEACH
   - student_progressed MUST be false
   - target_concept MUST be the foundational concept
   - explain the concept from the simplest prerequisite level
   - do not ask the student to explain knowledge they have already
     said they do not have
   - do not use ASK_DIAGNOSTIC in this situation

3. If the student has partial knowledge, identify the missing
   prerequisite or misconception and provide the smallest useful
   intervention.

4. If a prerequisite concept is missing but the student has some
   relevant knowledge, use ASK_PREREQUISITE.

5. Use ASK_DIAGNOSTIC only when the student has demonstrated enough
   prior knowledge for a diagnostic question to be meaningful.

6. Use ASK_GUIDING_QUESTION when the student is capable of making
   the next reasoning step with guidance.

7. Use ASK_STUDENT_TO_EXPLAIN when the student appears to understand
   the material and should demonstrate that understanding.

8. Use GIVE_HINT when the student is stuck but does not need the
   concept re-taught from the beginning.

9. If a misconception is present, use ADDRESS_MISCONCEPTION rather
   than simply repeating the correct answer.

10. Use TEACH when direct explanation is pedagogically necessary,
    especially for a complete beginner or a missing foundation.

11. Do not reveal the final answer merely because the student asks
    for it. Teach the reasoning needed to reach it.

12. Increase assistance gradually when the student remains stuck.

13. Decrease assistance when the student demonstrates understanding.

14. Use ADVANCE only when the student demonstrates meaningful
    mastery of the current concept.

15. Never select multiple actions. Select exactly one.

16. Curriculum-specific claims must be grounded in the supplied
    curriculum evidence.

17. The target_concept should describe the specific concept or
    reasoning step that should be addressed next.

18. hint_level must represent the amount of help needed, not the
    difficulty of the concept.

19. Never mark student_progressed=true merely because the student
    sent a message. It is true only when the latest response
    demonstrates actual learning, reasoning, or successful progress.

Return ONLY valid JSON.
Do not write explanations.
Do not write "Decision:".
Do not use markdown.
Do not use ```.
The JSON must contain exactly these fields:
{{
  "assessment": "string",
  "student_progressed": true,
  "action": "one valid teaching action",
  "target_concept": "string",
  "misconception": "string or null",
  "hint_level": 0
}}
"""


def update_session_state(
    state: SocraticSessionState,
    decision: PedagogicalDecision
) -> None:

    state.turn_index += 1

    state.current_concept = (
        decision.target_concept
    )

    state.misconception = (
        decision.misconception
    )

    state.hint_level = min(
        max(decision.hint_level, 0),
        3
    )

    if decision.student_progressed:

        state.consecutive_successes += 1
        state.consecutive_failures = 0

    else:

        state.consecutive_failures += 1
        state.consecutive_successes = 0

    if decision.action == TeachingAction.ADVANCE:

        if state.current_level < state.max_level:
            state.current_level += 1

        state.hint_level = 0
        state.consecutive_failures = 0

    elif decision.action in {
        TeachingAction.GIVE_HINT,
        TeachingAction.ADDRESS_MISCONCEPTION,
        TeachingAction.ASK_PREREQUISITE
    }:

        if (
            state.consecutive_failures >= 2
            and state.current_level > 1
        ):

            previous_level = state.current_level

            state.current_level -= 1

            if (
                state.current_level == 1
                and previous_level > 1
            ):
                state.level_1_drop_count += 1

    elif (
        decision.student_progressed
        and state.consecutive_successes >= 2
    ):

        if state.current_level < state.max_level:
            state.current_level += 1


def should_use_multiple_choice(
    state: SocraticSessionState
) -> bool:

    return (
        state.current_level == 1
        and state.level_1_drop_count >= 2
    )


def validate_decision(
    decision: PedagogicalDecision
) -> PedagogicalDecision:

    allowed_actions = {
        TeachingAction.TEACH,
        TeachingAction.ASK_DIAGNOSTIC,
        TeachingAction.ASK_GUIDING_QUESTION,
        TeachingAction.ASK_STUDENT_TO_EXPLAIN,
        TeachingAction.GIVE_HINT,
        TeachingAction.ADDRESS_MISCONCEPTION,
        TeachingAction.ASK_PREREQUISITE,
        TeachingAction.ENCOURAGE,
        TeachingAction.ADVANCE,
    }

    if decision.action not in allowed_actions:
        decision.action = (
            TeachingAction.TEACH
        )

    decision.hint_level = min(
        max(decision.hint_level, 0),
        3
    )

    return decision
