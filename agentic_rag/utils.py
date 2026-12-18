import json
import os
from typing import Any


def save_state(current_path: str, state: dict[str, Any]) -> str:
    """현재 그래프 상태를 {current_path}/data/state.json에 UTF-8로 저장한다."""
    data_dir = os.path.join(current_path, "data")
    os.makedirs(data_dir, exist_ok=True)
    state_path = os.path.join(data_dir, "state.json")

    serialized_messages = []
    for msg in state.get("messages", []):
        if isinstance(msg, tuple):
            serialized_messages.append(list(msg))
        else:
            cls_name = msg.__class__.__name__
            content = getattr(msg, "content", str(msg))
            serialized_messages.append([cls_name, content])

    serialized_tasks = []
    for task in state.get("task_history", []):
        if hasattr(task, "to_dict"):
            serialized_tasks.append(task.to_dict())
        elif isinstance(task, dict):
            serialized_tasks.append(task)
        else:
            serialized_tasks.append(str(task))

    refs = state.get("references", {}) or {}
    serialized_refs = {
        "queries": refs.get("queries", []),
        "docs": [
            doc.metadata if hasattr(doc, "metadata") else doc
            for doc in refs.get("docs", [])
        ],
    }

    payload = {
        "messages": serialized_messages,
        "task_history": serialized_tasks,
        "references": serialized_refs,
        "user_request": state.get("user_request", ""),
        "ai_recommendation": state.get("ai_recommendation", ""),
        "review_feedback": state.get("review_feedback", ""),
        "supervisor_call_count": state.get("supervisor_call_count", 0),
        "strategist_system_prompt": state.get("strategist_system_prompt", ""),
        "is_approved": state.get("is_approved", False),
        "book_proposal": state.get("book_proposal", ""),
    }

    with open(state_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=4)

    return state_path


def get_outline(current_path: str) -> str:
    """저장된 목차({current_path}/data/outline.md)를 반환한다."""
    outline_path = os.path.join(current_path, "data", "outline.md")
    if os.path.exists(outline_path):
        with open(outline_path, "r", encoding="utf-8") as f:
            return f.read()
    return "아직 작성된 목차가 없습니다."


def save_outline(current_path: str, outline: str) -> str:
    """목차를 {current_path}/data/outline.md에 저장하고 내용을 반환한다."""
    data_dir = os.path.join(current_path, "data")
    os.makedirs(data_dir, exist_ok=True)
    outline_path = os.path.join(data_dir, "outline.md")

    with open(outline_path, "w", encoding="utf-8") as f:
        f.write(outline)

    return outline


def save_book_proposal(current_path: str, proposal: str) -> str:
    """출간 기획서를 {current_path}/outputs/book_proposal.md에 저장하고 경로를 반환한다."""
    outputs_dir = os.path.join(current_path, "outputs")
    os.makedirs(outputs_dir, exist_ok=True)
    proposal_path = os.path.join(outputs_dir, "book_proposal.md")

    with open(proposal_path, "w", encoding="utf-8") as f:
        f.write(proposal)

    return proposal_path


def get_book_proposal(current_path: str) -> str:
    """저장된 출간 기획서({current_path}/outputs/book_proposal.md)를 반환한다."""
    proposal_path = os.path.join(current_path, "outputs", "book_proposal.md")
    if os.path.exists(proposal_path):
        with open(proposal_path, "r", encoding="utf-8") as f:
            return f.read()
    return ""
