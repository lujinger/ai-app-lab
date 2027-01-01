import json
import os
from collections.abc import AsyncGenerator

import httpx
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

app = FastAPI(title="ai-app-lab")

SYSTEM_MESSAGE = {"role": "system", "content": "你是一个简洁的助手。"}

conversation_histories: dict[str, list[dict[str, str]]] = {}

class ChatRequest(BaseModel):
    session_id: str = Field(min_length=1, max_length=64)
    message: str = Field(min_length=1)

def sse_event(data: dict) -> str:
    return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"


async def stream_chat(
    session_id: str,
    message: str,
) -> AsyncGenerator[str, None]:
    api_key = os.getenv("DEEPSEEK_API_KEY")
    if not api_key:
        yield sse_event({"type": "error", "content": "未设置 DEEPSEEK_API_KEY"})
        return

    history = conversation_histories.setdefault(session_id, [])
    messages = [
        SYSTEM_MESSAGE,
        *history,
        {"role": "user", "content": message},
    ]

    payload = {
        "model": "deepseek-v4-flash",
        "messages": messages,
        "stream": True,
        "stream_options": {"include_usage": True},
    }

    full_content = ""
    usage = None

    try:
        async with httpx.AsyncClient(timeout=60) as client:
            async with client.stream(
                    "POST",
                    "https://api.deepseek.com/chat/completions",
                    headers={"Authorization": f"Bearer {api_key}"},
                    json=payload,
            ) as resp:
                if resp.status_code != 200:
                    error_text = (await resp.aread()).decode(
                        "utf-8", errors="ignore"
                    )
                    yield sse_event(
                        {
                            "type": "error",
                            "content": f"DeepSeek 返回 {resp.status_code}: {error_text}",
                        }
                    )
                    return

                async for line in resp.aiter_lines():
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
                        yield sse_event(
                            {"type": "reasoning", "content": reasoning}
                        )

                    if content:
                        full_content += content
                        yield sse_event(
                            {"type": "answer", "content": content}
                        )
    except httpx.HTTPError as exc:
        print(f"[会话 {session_id}] 请求 DeepSeek 失败：{type(exc).__name__}")
        yield sse_event(
            {
                "type": "error",
                "content": f"请求 DeepSeek 失败（{type(exc).__name__}），请稍后重试",
            }
        )
        return

    if full_content:
        history.extend(
            [
                {"role": "user", "content": message},
                {"role": "assistant", "content": full_content},
            ]
        )

    print(f"[会话 {session_id}] 当前保存 {len(history)} 条历史消息")
    print(f"[完整回答] {full_content}")
    yield sse_event({"type": "done", "usage": usage})


@app.get("/")
async def root() -> dict:
    return {"status": "ok"}


@app.post("/chat")
async def chat(request: ChatRequest) -> StreamingResponse:
    return StreamingResponse(
        stream_chat(request.session_id, request.message),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )