import os
from openai import OpenAI
from sorcatic_engineV1 import SocraticSessionState, build_system_prompt, update_session_state, LLMPedagogicalResponse
from guardrails import passes_guardrail, apply_guardrail_fallback

client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

# Create a 5-level session state
session = SocraticSessionState(
    session_id="session_001",
    original_query="How does binary search work?",
    goal="Understand divide-and-conquer logic on ordered arrays"
)

def run_turn(user_text: str):
    prompt = build_system_prompt(session)
    
    # Request structured output from OpenAI
    response = client.beta.chat.completions.parse(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": prompt},
            {"role": "user", "content": user_text}
        ],
        response_format=LLMPedagogicalResponse
    )
    
    result: LLMPedagogicalResponse = response.choices[0].message.parsed
    output_question = result.next_question

    # GUARDRAIL CHECK
    is_safe, reason = passes_guardrail(output_question)
    
    if not is_safe:
        print(f"\n⚠️ GUARDRAIL TRIGGERED: {reason}")
        # Intercept and replace with fallback question
        output_question = apply_guardrail_fallback(session.current_level)
    else:
        # Update state level only if guardrail passed
        update_session_state(session, result.user_progressed)

    print(f"\n[Diagnostic]: {result.assessment}")
    print(f"[State -> Level: {session.current_level} | Drop Count: {session.level_1_drop_count}]")
    print(f"Engine: {output_question}")

# Test run
run_turn("Binary search works by looking at every element sequentially from start to end.")