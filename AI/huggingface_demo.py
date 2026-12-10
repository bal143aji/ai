import os

from dotenv import load_dotenv
from huggingface_hub import InferenceClient


load_dotenv()


def generate(history: list[dict], system_prompt: str) -> str:
    token = os.getenv("HUGGINGFACE_TOKEN")
    if not token:
        raise RuntimeError("HUGGINGFACE_TOKEN is not set")

    messages = [{"role": "system", "content": system_prompt}] + history

    client = InferenceClient(token=token)
    response = client.chat.completions.create(
        model="deepseek-ai/DeepSeek-V4.1-Flash",
        messages=messages,
        max_tokens=256,
    )
    return response.choices[0].message.content
