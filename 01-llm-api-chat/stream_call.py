import json
import os

import httpx

api_key = os.environ["DEEPSEEK_API_KEY"]

payload = {
    "model": "deepseek-v4-flash",
    "messages": [
        {"role": "system", "content": "你是一个简洁的助手。"},
        {"role": "user", "content": "用三句话解释什么是列表，并举一个生活中的例子"},
    ],
    "stream": True,
    "stream_options": {"include_usage": True},
}

full_content = ""
usage = None
started_reasoning = False
started_answer = False

with httpx.stream(
    "POST",
    "https://api.deepseek.com/chat/completions",
    headers={"Authorization": f"Bearer {api_key}"},
    json=payload,
    timeout=60,
) as resp:
    resp.raise_for_status()

    for line in resp.iter_lines():
        if not line.startswith("data:"):
            continue

        data_text = line.removeprefix("data:").strip()
        if data_text == "[DONE]":
            break

        chunk = json.loads(data_text)

        if chunk.get("usage"):
            usage = chunk["usage"]

        choices = chunk.get("choices") or []
        if not choices:
            continue

        delta = choices[0].get("delta") or {}
        reasoning = delta.get("reasoning_content")
        content = delta.get("content")

        if reasoning:
            if not started_reasoning:
                print("[思考]")
                started_reasoning = True
            print(reasoning, end="", flush=True)

        if content:
            if not started_answer:
                print("\n\n[回答]")
                started_answer = True
            print(content, end="", flush=True)
            full_content += content

print("\n\n[完整回答]")
print(full_content)
print("[usage]")
print(usage)