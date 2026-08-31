import os
from openai import OpenAI

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.environ["OPENROUTER_API_KEY"]
)

response = client.responses.create(
    model="openrouter/free",
    input="Say hello in one sentence."
)

print(response.output_text)