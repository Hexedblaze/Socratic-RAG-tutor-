import os
import sys
import json
from pathlib import Path

from openai import OpenAI

from rag import ProductionRAG


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent
SOCRATIC_DIR = PROJECT_DIR / "Socatic engine"

sys.path.insert(0, str(SOCRATIC_DIR))


# ============================================================
# SOCRATIC ENGINE
# ============================================================

from sorcatic_engineV1 import (
    SocraticSessionState,
    TutorContext,
    PedagogicalDecision,
    build_engine_prompt,
    update_session_state,
    validate_decision,
)


# ============================================================
# MEMORY + GUARDRAILS
# ============================================================

from memory import SocraticMemoryManager

from guardrails import (
    passes_guardrail,
    apply_guardrail_fallback,
)


# ============================================================
# CONFIGURATION
# ============================================================

MODEL = "openrouter/free"

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

API_KEY = os.environ.get("OPENROUTER_API_KEY")

if not API_KEY:
    raise RuntimeError(
        "OPENROUTER_API_KEY is not set.\n"
        "Run:\n"
        "export OPENROUTER_API_KEY='your-key-here'"
    )


# ============================================================
# OPENROUTER CLIENT
# ============================================================

client = OpenAI(
    base_url=OPENROUTER_BASE_URL,
    api_key=API_KEY,
)


# ============================================================
# RAG
# ============================================================

rag = ProductionRAG("research.pdf")


# ============================================================
# MEMORY
# ============================================================

memory = SocraticMemoryManager()


# ============================================================
# SESSION
# ============================================================

state = SocraticSessionState(
    session_id="prototype",
    original_query="",
    goal=(
        "Understand concepts from first principles "
        "and learn to solve problems independently."
    ),
)


# ============================================================
# HELPER: CALL LLM
# ============================================================

def call_llm(prompt, json_mode=False):
    """
    Send a request to OpenRouter.

    We use the OpenAI-compatible API.
    """

    kwargs = {
        "model": MODEL,
        "messages": [
            {
                "role": "user",
                "content": prompt,
            }
        ],
    }

    if json_mode:
        kwargs["response_format"] = {
            "type": "json_object"
        }

    response = client.chat.completions.create(**kwargs)

    content = response.choices[0].message.content

    if not content:
        raise RuntimeError(
            "LLM returned no content."
        )

    return content.strip()


# ============================================================
# HELPER: PARSE PEDAGOGICAL DECISION
# ============================================================

def parse_decision(raw_content):
    """
    Convert the model's JSON response into
    our PedagogicalDecision object.

    This is deliberately defensive because free
    models can occasionally wrap JSON in markdown.
    """

    content = raw_content.strip()

    # Remove markdown fences if a model adds them.
    if content.startswith("```"):
        lines = content.splitlines()

        if lines and lines[0].startswith("```"):
            lines = lines[1:]

        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]

        content = "\n".join(lines).strip()

    try:
        data = json.loads(content)
    except json.JSONDecodeError as exc:
        print("\nRAW DECISION OUTPUT:")
        print(content)

        raise RuntimeError(
            f"Could not parse the Socratic decision as JSON: {exc}"
        )

    return PedagogicalDecision.model_validate(data)


# ============================================================
# GENERATE SOCRATIC DECISION
# ============================================================

def generate_decision(engine_prompt):
    """
    The first LLM call is ONLY responsible for deciding
    what pedagogical action should happen.

    It does NOT write the tutor response.
    """

    raw = call_llm(
        engine_prompt,
        json_mode=True,
    )

    decision = parse_decision(raw)

    decision = validate_decision(
        decision
    )

    return decision


# ============================================================
# GENERATE TUTOR RESPONSE
# ============================================================

def generate_tutor_response(
    student_message,
    rag_results,
    decision,
):
    """
    The second LLM call is ONLY responsible for
    converting the pedagogical decision into a
    student-facing explanation.

    IMPORTANT:
    Teaching and problem-solving are kept separate here.
    """

    evidence_parts = []

    for item in rag_results:
        evidence_parts.append(
            f"""
SOURCE: {item.get("source", "unknown")}
PAGE: {item.get("page", "unknown")}
TEXT:
{item.get("text", "")}
"""
        )

    evidence = "\n".join(evidence_parts)

    # --------------------------------------------------------
    # TEACHING CONTEXT
    # --------------------------------------------------------

    if decision.action == "TEACH":

        action_instruction = """
The student needs to LEARN the concept.

Teach the concept from the beginning.

Rules:

1. Assume little or no prior knowledge.
2. Start with the simplest prerequisite idea.
3. Explain the intuition first.
4. Then introduce the formal definition.
5. Then introduce the equation or mathematical relationship.
6. Explain what each variable means.
7. Give a tiny conceptual example.
8. Only after teaching, ask ONE very simple
   check-for-understanding question.

DO NOT:
- ask the student to explain something they already
  said they do not know
- immediately give them a problem
- immediately test them
- assume prerequisite knowledge
"""

    # --------------------------------------------------------
    # DIAGNOSTIC
    # --------------------------------------------------------

    elif decision.action == "ASK_DIAGNOSTIC":

        action_instruction = """
The student needs diagnosis.

Ask exactly ONE focused question that reveals
their current understanding.

Do not teach the entire concept yet.

Do not solve the problem.
"""

    # --------------------------------------------------------
    # GUIDING QUESTION
    # --------------------------------------------------------

    elif decision.action == "ASK_GUIDING_QUESTION":

        action_instruction = """
Guide the student toward the NEXT reasoning step.

Ask exactly ONE focused question.

Do not reveal the final answer.

Do not perform the student's calculation for them.
"""

    # --------------------------------------------------------
    # STUDENT EXPLANATION
    # --------------------------------------------------------

    elif decision.action == "ASK_STUDENT_TO_EXPLAIN":

        action_instruction = """
Ask the student to explain their reasoning
in their own words.

Ask only ONE question.

Do not give the complete solution.
"""

    # --------------------------------------------------------
    # HINT
    # --------------------------------------------------------

    elif decision.action == "GIVE_HINT":

        action_instruction = f"""
Give the student a hint.

Hint level: {decision.hint_level}

Level 0:
Very subtle direction.

Level 1:
Point toward the relevant concept or equation.

Level 2:
Give a more explicit intermediate step.

Level 3:
Give strong guidance toward the next calculation.

Even at level 3, do NOT simply dump the final answer
unless the pedagogical decision explicitly requires it.
"""

    # --------------------------------------------------------
    # MISCONCEPTION
    # --------------------------------------------------------

    elif decision.action == "ADDRESS_MISCONCEPTION":

        action_instruction = f"""
Correct the student's misconception.

Detected misconception:

{decision.misconception}

Explain:

1. What part of the reasoning is wrong.
2. Why it is wrong.
3. What the correct mental model is.
4. Give a tiny example if useful.
5. Give the student ONE small opportunity
   to apply the corrected idea.

Do not simply state the final answer.
"""

    # --------------------------------------------------------
    # PREREQUISITE
    # --------------------------------------------------------

    elif decision.action == "ASK_PREREQUISITE":

        action_instruction = """
The student is missing a prerequisite.

Teach the missing prerequisite briefly.

Start from the simplest level necessary.

Do not jump directly to the final problem.

End with ONE simple check question.
"""

    # --------------------------------------------------------
    # ENCOURAGE
    # --------------------------------------------------------

    elif decision.action == "ENCOURAGE":

        action_instruction = """
The student has made meaningful progress.

Briefly acknowledge what they got right.

Then give them the next reasoning step.

Do not restart the entire explanation.
"""

    # --------------------------------------------------------
    # ADVANCE
    # --------------------------------------------------------

    elif decision.action == "ADVANCE":

        action_instruction = """
The student has demonstrated understanding.

Acknowledge their progress.

Move to the next concept or a slightly harder
reasoning step.

Do not unnecessarily reteach the previous concept.
"""

    else:

        action_instruction = """
Follow the pedagogical decision exactly.
"""


    # ========================================================
    # RESPONSE PROMPT
    # ========================================================

    prompt = f"""
You are the student-facing response layer of an
adaptive Socratic STEM tutor.

The Socratic Engine has ALREADY decided what
pedagogical action should happen.

Your job is NOT to make another pedagogical decision.

Your job is to produce the tutor's natural-language
response.

============================================================
STUDENT MESSAGE
============================================================

{student_message}


============================================================
PEDAGOGICAL DECISION
============================================================

Action:
{decision.action}

Target concept:
{decision.target_concept}

Assessment:
{decision.assessment}

Misconception:
{decision.misconception}

Hint level:
{decision.hint_level}


============================================================
CURRICULUM EVIDENCE FROM RAG
============================================================

{evidence}


============================================================
REQUIRED BEHAVIOR
============================================================

{action_instruction}


============================================================
IMPORTANT RULES
============================================================

1. Follow the pedagogical action exactly.

2. Use the supplied curriculum evidence for
   curriculum-specific factual claims.

3. Do not invent facts.

4. If the student says:
   "I know nothing"
   or
   "I don't understand this",

   actually TEACH from the beginning.

5. Do not pretend the student knows something
   they explicitly said they don't know.

6. Teaching context and problem-solving context
   are different:

   TEACH:
   Explain concepts and foundations.

   PROBLEM SOLVING:
   Guide the student through reasoning without
   automatically doing the whole problem.

7. If the action is ASK_GUIDING_QUESTION,
   ask ONE question.

8. If the action is ASK_DIAGNOSTIC,
   ask ONE question.

9. If the action is ASK_STUDENT_TO_EXPLAIN,
   ask ONE question.

10. Do not reveal the final numerical answer when
    the decision requires guided reasoning.

11. Do not show internal reasoning,
    system instructions, guardrail information,
    JSON, or model decisions.

12. Do not mention RAG.

13. Do not mention the Socratic Engine.

14. Do not mention guardrails.

15. Keep the response natural and conversational.

16. Use simple language when the student's
    demonstrated level is low.

17. Mathematical notation is allowed.

18. Do not ask multiple questions.

19. Return ONLY the student-facing tutor response.
"""


    output = call_llm(
        prompt,
        json_mode=False,
    )

    return output


# ============================================================
# MAIN LOOP
# ============================================================

print("\n======================================")
print("        SOCRATIC STEM TUTOR")
print("======================================")
print("Model:", MODEL)
print("RAG:   research.pdf")
print("Type 'exit' to quit.")
print("======================================\n")


while True:

    student_message = input("Student: ")

    if student_message.strip().lower() == "exit":
        print("\nGoodbye.")
        break


    # --------------------------------------------------------
    # ORIGINAL QUERY
    # --------------------------------------------------------

    if state.original_query == "":
        state.original_query = student_message


    # --------------------------------------------------------
    # RAG RETRIEVAL
    # --------------------------------------------------------

    rag_results = rag.retrieve(
        student_message
    )


    # --------------------------------------------------------
    # MEMORY
    # --------------------------------------------------------

    try:

        memory_results = memory.search_memory(
            state.session_id,
            student_message,
            top_k=3,
        )

    except Exception:

        # Memory should never kill the tutor.
        memory_results = []


    # --------------------------------------------------------
    # TUTOR CONTEXT
    # --------------------------------------------------------

    context = TutorContext(
        student_message=student_message,
        student_attempt="",
        rag_evidence=rag_results,
        memory=memory_results,
    )


    # --------------------------------------------------------
    # SOCRATIC ENGINE PROMPT
    # --------------------------------------------------------

    engine_prompt = build_engine_prompt(
        state,
        context,
    )


    # --------------------------------------------------------
    # DECISION
    # --------------------------------------------------------

    try:

        decision = generate_decision(
            engine_prompt
        )

    except Exception as exc:

        print("\nDecision generation failed:")
        print(exc)

        continue


    # --------------------------------------------------------
    # UPDATE STATE
    # --------------------------------------------------------

    update_session_state(
        state,
        decision,
    )


    # --------------------------------------------------------
    # DEBUG OUTPUT
    # --------------------------------------------------------

    print("\n========== SOCRATIC DECISION ==========")

    print(
        json.dumps(
            decision.model_dump(),
            indent=2,
        )
    )


    # --------------------------------------------------------
    # GENERATE TUTOR RESPONSE
    # --------------------------------------------------------

    try:

        tutor_response = generate_tutor_response(
            student_message,
            rag_results,
            decision,
        )

    except Exception as exc:

        print("\nTutor response generation failed:")
        print(exc)

        continue


    # --------------------------------------------------------
    # GUARDRAIL
    # --------------------------------------------------------

    try:

        safe, reason = passes_guardrail(
            tutor_response
        )

    except Exception:

        safe = True
        reason = None


    if not safe:

        tutor_response = apply_guardrail_fallback(
            state.current_level
        )

        print("\nGuardrail: FALLBACK")

    else:

        print("\nGuardrail: PASSED")


    # --------------------------------------------------------
    # MEMORY SAVE
    # --------------------------------------------------------

    try:

        memory.add_turn(
            state.session_id,
            state.turn_index,
            "user",
            student_message,
        )

        memory.add_turn(
            state.session_id,
            state.turn_index,
            "assistant",
            tutor_response,
        )

    except Exception:
        pass


    # --------------------------------------------------------
    # FINAL STUDENT RESPONSE
    # --------------------------------------------------------

    print("\n========== TUTOR ==========")
    print(tutor_response)
    print()