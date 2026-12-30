import os
import httpx

api_key = os.environ["DEEPSEEK_API_KEY"]

resp = httpx.post(
    "https://api.deepseek.com/chat/completions",
    headers={"Authorization": f"Bearer {api_key}"},
    json={
        "model": "deepseek-v4-flash",
        "messages": [
            # {"role": "system", "content": "你是一个简洁的助手，回答不超过两句话。"},
            {"role": "system", "content": "我刚才问了什么？"},
            {"role": "user", "content": "用一句话解释什么是向量数据库"},
        ],
    },
    timeout=60,
)
resp.raise_for_status()
data = resp.json()

print(data["choices"][0]["message"]["content"])
print(data["usage"])  # 这次用了多少 token