"""
api.py — Web API + trang chat tĩnh cho phần demo.

Chạy:
    .venv/Scripts/python.exe src/api.py
    # rồi mở http://127.0.0.1:8000

Endpoint:
    GET  /              trang chat
    POST /chat          {"message": "...", "session_id": "..."} -> câu trả lời
    POST /explain       {"message": "..."} -> chẩn đoán chi tiết
    GET  /stats         thống kê kho dữ liệu
    POST /reset         xóa lịch sử của một phiên

Mỗi `session_id` có một `DialogueState` riêng, nhờ vậy hai người dùng mở hai
tab khác nhau sẽ không giẫm lên ngữ cảnh của nhau — "tóm tắt bài đó" của
người này không lấy nhầm bài của người kia.

Vì sao có KHÓA (sửa theo review 28/11/2026): FastAPI chạy endpoint `def` trong một
threadpool, nên hai request có thể chạy SONG SONG. Bot dùng chung một đối tượng
và mỗi request gắn state của phiên mình vào `bot.state` rồi gọi `respond()` — không
có khóa thì request B có thể gắn state của B vào giữa lúc A đang trả lời, và A
ghi nhớ kết quả vào hội thoại của B. Khóa giữ cặp "gắn state + trả lời" nguyên
khối. Mỗi câu chỉ mất ~25 ms nên khóa không làm chậm đáng kể ở quy mô demo.

Số phiên giữ trong bộ nhớ có giới hạn (MAX_SESSIONS, bỏ phiên lâu không dùng nhất),
để server chạy lâu không phình bộ nhớ.
"""

from __future__ import annotations

import os
import sys
import threading
import uuid
from collections import OrderedDict
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

from chatbot import NewsChatbot, build_default_bot
from dialogue import DialogueState

WEB_DIR = Path(__file__).resolve().parent / "web"

MAX_SESSIONS = 1000

# Mô hình được nạp MỘT lần lúc khởi động (mất vài giây vì phải dựng index),
# sau đó mọi request dùng chung.
bot: NewsChatbot | None = None

# Trạng thái hội thoại tách riêng theo phiên; OrderedDict để bỏ phiên cũ nhất.
sessions: "OrderedDict[str, DialogueState]" = OrderedDict()
_lock = threading.Lock()


def _session(session_id: str) -> DialogueState:
    """Lấy (hoặc tạo) state của một phiên, đánh dấu vừa dùng. Gọi khi ĐANG giữ _lock."""
    state = sessions.pop(session_id, None) or DialogueState()
    sessions[session_id] = state
    while len(sessions) > MAX_SESSIONS:
        sessions.popitem(last=False)
    return state


class ChatRequest(BaseModel):
    message: str
    session_id: str | None = None


class ExplainRequest(BaseModel):
    message: str


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Nạp mô hình một lần lúc khởi động (thay cho @app.on_event đã bị deprecate)."""
    global bot
    print("Đang nạp corpus và huấn luyện mô hình...", file=sys.stderr)
    # SEMANTIC=1 python src/api.py -> bật lớp tìm theo nghĩa (docs/12)
    bot = build_default_bot(semantic=True if os.environ.get("SEMANTIC") == "1" else None)
    s = bot.retriever.stats()
    print(f"Sẵn sàng: {s['n_documents']} bài, {s['vocabulary_size']:,} term", file=sys.stderr)
    yield


app = FastAPI(title="Chatbot tin tức tiếng Việt", version="1.0", lifespan=lifespan)


@app.get("/")
def index():
    return FileResponse(WEB_DIR / "index.html")


@app.post("/chat")
def chat(req: ChatRequest):
    if bot is None:
        return JSONResponse({"error": "Mô hình chưa sẵn sàng."}, status_code=503)

    session_id = req.session_id or str(uuid.uuid4())
    # Gắn state của đúng phiên này vào bot rồi trả lời — NGUYÊN KHỐI dưới khóa.
    with _lock:
        bot.state = _session(session_id)
        reply = bot.respond(req.message)

    return {
        "session_id": session_id,
        "reply": reply.text,
        "intent": reply.intent,
        "confidence": round(reply.confidence, 4),
        "route": reply.route,
        "sources": reply.sources,
        "entities": reply.entities,
    }


@app.post("/explain")
def explain(req: ExplainRequest):
    if bot is None:
        return JSONResponse({"error": "Mô hình chưa sẵn sàng."}, status_code=503)
    with _lock:
        return bot.explain(req.message)


@app.get("/stats")
def stats():
    if bot is None:
        return JSONResponse({"error": "Mô hình chưa sẵn sàng."}, status_code=503)
    return bot.retriever.stats()


@app.post("/reset")
def reset(req: ChatRequest):
    with _lock:
        if req.session_id and req.session_id in sessions:
            sessions[req.session_id].reset()
    return {"ok": True}


def main() -> int:
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="warning")
    return 0


if __name__ == "__main__":
    sys.exit(main())
