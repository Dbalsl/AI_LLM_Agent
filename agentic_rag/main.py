import os
from typing import Any, Dict, List, Optional

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import MemorySaver
from pydantic import BaseModel

from book_writer import CURRENT_PATH, build_graph, validate_env
from utils import get_book_proposal, get_outline

app = FastAPI(
    title="LangGraph Collaborative Book Outline & Proposal API",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

memory = MemorySaver()
graph = build_graph(checkpointer=memory)


class ChatRequest(BaseModel):
    thread_id: str
    message: str
    approve: bool = False


def _serialize_messages(messages: List[Any]) -> List[Dict[str, str]]:
    result = []
    for msg in messages or []:
        result.append(
            {
                "type": msg.__class__.__name__,
                "content": getattr(msg, "content", str(msg)),
            }
        )
    return result


def _serialize_tasks(tasks: List[Any]) -> List[Dict[str, Any]]:
    result = []
    for t in tasks or []:
        if hasattr(t, "to_dict"):
            result.append(t.to_dict())
        elif isinstance(t, dict):
            result.append(t)
    return result


@app.get("/health")
def health_check() -> Dict[str, str]:
    """Cloud Run 헬스체크 엔드포인트."""
    return {"status": "ok"}


@app.post("/chat")
def chat(req: ChatRequest) -> Dict[str, Any]:
    """사용자 메시지 또는 최종 승인 요청을 받아 LangGraph 에이전트를 실행한다."""
    validate_env()
    config = {"configurable": {"thread_id": req.thread_id}}

    input_payload: Dict[str, Any] = {
        "messages": [HumanMessage(content=req.message)],
        "is_approved": req.approve,
    }

    try:
        state = graph.invoke(input_payload, config=config)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    outline_text = get_outline(CURRENT_PATH)
    proposal_text = state.get("book_proposal") or get_book_proposal(CURRENT_PATH)

    return {
        "thread_id": req.thread_id,
        "outline": outline_text,
        "book_proposal": proposal_text,
        "is_approved": bool(state.get("is_approved", False)),
        "user_request": state.get("user_request", ""),
        "ai_recommendation": state.get("ai_recommendation", ""),
        "review_feedback": state.get("review_feedback", ""),
        "task_history": _serialize_tasks(state.get("task_history", [])),
        "messages": _serialize_messages(state.get("messages", [])),
    }


@app.get("/state/{thread_id}")
def get_thread_state(thread_id: str) -> Dict[str, Any]:
    """현재 스레드 상태와 outline.md, book_proposal.md 내용을 조회한다."""
    config = {"configurable": {"thread_id": thread_id}}
    snapshot = graph.get_state(config)
    values = snapshot.values if snapshot and snapshot.values else {}

    return {
        "thread_id": thread_id,
        "outline": get_outline(CURRENT_PATH),
        "book_proposal": values.get("book_proposal") or get_book_proposal(CURRENT_PATH),
        "is_approved": bool(values.get("is_approved", False)),
        "user_request": values.get("user_request", ""),
        "ai_recommendation": values.get("ai_recommendation", ""),
        "review_feedback": values.get("review_feedback", ""),
        "task_history": _serialize_tasks(values.get("task_history", [])),
        "messages": _serialize_messages(values.get("messages", [])),
    }


@app.get("/proposal/{thread_id}")
def get_proposal(thread_id: str, download: Optional[bool] = False):
    """생성된 ./outputs/book_proposal.md 내용 조회 또는 파일 다운로드를 반환한다."""
    config = {"configurable": {"thread_id": thread_id}}
    snapshot = graph.get_state(config)
    values = snapshot.values if snapshot and snapshot.values else {}
    proposal_text = values.get("book_proposal") or get_book_proposal(CURRENT_PATH)

    if not proposal_text:
        raise HTTPException(
            status_code=404,
            detail="아직 생성된 출간 기획서(book_proposal.md)가 없습니다.",
        )

    if download:
        return PlainTextResponse(
            content=proposal_text,
            media_type="text/markdown; charset=utf-8",
            headers={
                "Content-Disposition": 'attachment; filename="book_proposal.md"'
            },
        )

    return {
        "thread_id": thread_id,
        "book_proposal": proposal_text,
        "file_path": "./outputs/book_proposal.md",
    }


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8080))
    uvicorn.run("main:app", host="0.0.0.0", port=port, reload=False)
