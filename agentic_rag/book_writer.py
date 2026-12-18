import os
from datetime import datetime
from typing import Annotated, Any, List
from typing_extensions import TypedDict

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from models import BusinessAnalysisResult, Task
from tools import add_web_pages_json_to_chroma, retrieve, web_search
from utils import (
    get_outline,
    save_book_proposal,
    save_outline,
    save_state,
)

load_dotenv()

CURRENT_PATH = os.path.dirname(os.path.abspath(__file__))


def validate_env() -> None:
    """필수 API 키 환경변수가 설정되어 있는지 검증한다."""
    missing = [
        key for key in ("GOOGLE_API_KEY", "TAVILY_API_KEY") if not os.getenv(key)
    ]
    if missing:
        raise EnvironmentError(
            f"필수 환경변수가 설정되지 않았습니다: {', '.join(missing)}"
        )


llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.2)


class State(TypedDict):
    messages: Annotated[List[AnyMessage | str], add_messages]
    task_history: List[Task]
    references: dict
    user_request: str
    ai_recommendation: str
    review_feedback: str
    supervisor_call_count: int
    strategist_system_prompt: str
    is_approved: bool
    book_proposal: str


def _format_references(references: dict) -> str:
    """references 딕셔너리를 프롬프트에 삽입하기 좋은 문자열로 요약한다."""
    if not references:
        return "참고자료 없음"
    queries = references.get("queries", [])
    docs: List[Document] = references.get("docs", [])
    lines = [f"검색 쿼리: {', '.join(queries) if queries else '없음'}"]
    for idx, doc in enumerate(docs[:15], start=1):
        meta = doc.metadata if hasattr(doc, "metadata") else {}
        title = meta.get("title", "제목 없음")
        source = meta.get("source", "URL 없음")
        snippet = (
            doc.page_content[:300].replace("\n", " ")
            if hasattr(doc, "page_content")
            else str(doc)[:300]
        )
        lines.append(f"[{idx}] {title} ({source})\n    요약: {snippet}...")
    return "\n".join(lines)


def _verify_and_complete_task(state: State, expected_agent: str) -> List[Task]:
    """실행 에이전트의 마지막 Task가 본인 것인지 검증하고 완료 처리한다."""
    task_history = list(state.get("task_history", []))
    if not task_history:
        raise ValueError(f"[{expected_agent}] 실행할 Task가 없습니다.")
    last_task = task_history[-1]
    if last_task.agent != expected_agent:
        raise ValueError(
            f"잘못된 에이전트 호출: 예상={expected_agent}, 실제={last_task.agent}"
        )
    last_task.done = True
    last_task.done_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    task_history[-1] = last_task
    return task_history


def business_analyst(state: State) -> dict[str, Any]:
    """사용자 요구사항을 구체화하고 다음 단계 방향(ai_recommendation)을 도출한다."""
    outline = get_outline(CURRENT_PATH)
    references = state.get("references") or {"queries": [], "docs": []}
    review_feedback = state.get("review_feedback", "")
    prev_request = state.get("user_request", "")
    messages = state.get("messages", [])

    recent_msgs = "\n".join(
        f"- {m.__class__.__name__}: {getattr(m, 'content', str(m))}"
        for m in messages[-8:]
    )

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "당신은 AI 출판 프로젝트의 Business Analyst입니다. "
                "사용자의 최근 발언, 이전 요구사항, 참고자료, 현재 목차, 리뷰어 피드백을 종합 분석하여 "
                "1) '- 목표: OOOO \\n 방법: OOOO' 형식의 user_request와 "
                "2) AI 팀이 취해야 할 최적의 다음 단계 방향(ai_recommendation)을 도출하세요.",
            ),
            (
                "human",
                "[이전 요구사항]\n{prev_request}\n\n"
                "[현재 목차]\n{outline}\n\n"
                "[리뷰어 피드백]\n{review_feedback}\n\n"
                "[참고자료]\n{references}\n\n"
                "[최근 대화]\n{recent_msgs}",
            ),
        ]
    )

    chain = prompt | llm.with_structured_output(BusinessAnalysisResult)
    result: BusinessAnalysisResult = chain.invoke(
        {
            "prev_request": prev_request or "없음",
            "outline": outline,
            "review_feedback": review_feedback or "없음",
            "references": _format_references(references),
            "recent_msgs": recent_msgs or "없음",
        }
    )

    msg = AIMessage(
        content=(
            f"[Business Analyst]\n"
            f"{result.user_request}\n"
            f"- AI 추천 방향: {result.ai_recommendation}"
        )
    )

    updated_state = dict(state)
    updated_state["user_request"] = result.user_request
    updated_state["ai_recommendation"] = result.ai_recommendation
    updated_state["messages"] = list(messages) + [msg]
    save_state(CURRENT_PATH, updated_state)

    return {
        "messages": [msg],
        "user_request": result.user_request,
        "ai_recommendation": result.ai_recommendation,
    }


def supervisor(state: State) -> dict[str, Any]:
    """다음 실행 에이전트를 결정하고 무한 루프를 방지한다."""
    call_count = state.get("supervisor_call_count", 0) + 1
    task_history = list(state.get("task_history", []))
    outline = get_outline(CURRENT_PATH)
    review_feedback = state.get("review_feedback", "")
    ai_recommendation = state.get("ai_recommendation", "")
    messages = state.get("messages", [])

    if call_count > 2:
        new_task = Task(
            agent="communicator",
            description=(
                "supervisor 누적 호출 횟수(2회)를 초과하여 현재까지의 진행 상황과 "
                "AI 추천안을 사용자에게 보고하고 피드백 또는 승인을 요청합니다."
            ),
        )
        task_history.append(new_task)
        msg = AIMessage(
            content=(
                f"[Supervisor] 호출 횟수 초과({call_count}회) -> communicator로 강제 전환합니다."
            )
        )
        return {
            "messages": [msg],
            "task_history": task_history,
            "supervisor_call_count": call_count,
        }

    recent_msgs = "\n".join(
        f"- {getattr(m, 'content', str(m))[:200]}" for m in messages[-6:]
    )

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "당신은 AI 출판 팀의 총괄 Supervisor입니다. 아래 우선순위에 따라 다음 실행 에이전트(Task)를 선택하세요.\n"
                "1. 자료 확보가 필요하면 반드시 'vector_search_agent'를 최우선으로 지시하세요.\n"
                "2. 'vector_search_agent' 시도 후에도 참고자료가 부족할 경우에만 'web_search_agent'를 지시하세요.\n"
                "3. 요구사항과 자료가 충분하거나 outline_reviewer의 수정 제안이 있으면 'content_strategist'를 지시하세요.\n"
                "4. 스스로 판단할 수 없거나 리뷰를 통과해 사용자 보고·승인이 필요하면 'communicator'를 지시하세요.",
            ),
            (
                "human",
                "[AI 추천 방향]\n{ai_recommendation}\n\n"
                "[리뷰어 피드백]\n{review_feedback}\n\n"
                "[현재 목차]\n{outline}\n\n"
                "[최근 대화]\n{recent_msgs}",
            ),
        ]
    )

    chain = prompt | llm.with_structured_output(Task)
    new_task: Task = chain.invoke(
        {
            "ai_recommendation": ai_recommendation,
            "review_feedback": review_feedback or "없음",
            "outline": outline,
            "recent_msgs": recent_msgs or "없음",
        }
    )
    new_task.done = False
    new_task.done_at = ""
    task_history.append(new_task)

    msg = AIMessage(
        content=f"[Supervisor] 다음 에이전트 지정: {new_task.agent} ({new_task.description})"
    )
    return {
        "messages": [msg],
        "task_history": task_history,
        "supervisor_call_count": call_count,
    }


def vector_search_agent(state: State) -> dict[str, Any]:
    """Chroma 벡터 DB에서 관련 자료를 우선 검색하고 결과를 누적한다."""
    task_history = _verify_and_complete_task(state, "vector_search_agent")
    references = state.get("references") or {"queries": [], "docs": []}
    queries: List[str] = list(references.get("queries", []))
    docs: List[Document] = list(references.get("docs", []))
    existing_contents = {d.page_content for d in docs if hasattr(d, "page_content")}

    outline = get_outline(CURRENT_PATH)
    last_task_desc = task_history[-1].description
    user_req = state.get("user_request", "")

    llm_with_tools = llm.bind_tools([retrieve])
    plan_msg = llm_with_tools.invoke(
        [
            SystemMessage(
                content="벡터 DB 검색 에이전트입니다. 작업 지시에 맞는 검색 쿼리로 retrieve 도구를 호출하세요."
            ),
            HumanMessage(
                content=f"작업: {last_task_desc}\n요구사항: {user_req}\n현재 목차:\n{outline[:1000]}"
            ),
        ]
    )

    retrieved_count = 0
    tool_calls = getattr(plan_msg, "tool_calls", []) or []
    if not tool_calls:
        tool_calls = [{"name": "retrieve", "args": {"query": last_task_desc, "top_k": 5}}]

    for tc in tool_calls:
        args = tc.get("args", {})
        query = args.get("query", last_task_desc)
        if query not in queries:
            queries.append(query)
        found_docs = retrieve.invoke(args)
        for d in found_docs:
            if d.page_content not in existing_contents:
                existing_contents.add(d.page_content)
                docs.append(d)
                retrieved_count += 1

    msg = AIMessage(
        content=(
            f"[VECTOR SEARCH AGENT] 검색 완료 (쿼리 {len(tool_calls)}건, 신규 문서 {retrieved_count}건 추가, "
            f"누적 문서 {len(docs)}건). business_analyst는 자료 충분성 및 웹 검색 필요 여부를 판단하세요."
        )
    )

    return {
        "messages": [msg],
        "task_history": task_history,
        "references": {"queries": queries, "docs": docs},
    }


def web_search_agent(state: State) -> dict[str, Any]:
    """부족한 자료를 웹에서 검색해 Chroma DB에 적재하고 vector_search_agent Task를 생성한다."""
    task_history = _verify_and_complete_task(state, "web_search_agent")
    last_task_desc = task_history[-1].description
    user_req = state.get("user_request", "")
    outline = get_outline(CURRENT_PATH)

    llm_with_tools = llm.bind_tools([web_search])
    plan_msg = llm_with_tools.invoke(
        [
            SystemMessage(
                content="웹 검색 에이전트입니다. 부족한 정보를 확보하기 위해 web_search 도구를 호출하세요."
            ),
            HumanMessage(
                content=f"작업: {last_task_desc}\n요구사항: {user_req}\n현재 목차:\n{outline[:800]}"
            ),
        ]
    )

    tool_calls = getattr(plan_msg, "tool_calls", []) or []
    if not tool_calls:
        tool_calls = [{"name": "web_search", "args": {"query": last_task_desc}}]

    total_chunks = 0
    searched_queries = []
    for tc in tool_calls:
        args = tc.get("args", {})
        searched_queries.append(args.get("query", ""))
        _, json_path = web_search.invoke(args)
        total_chunks += add_web_pages_json_to_chroma(json_path)

    next_task = Task(
        agent="vector_search_agent",
        description=f"웹 검색으로 적재된 최신 자료({', '.join(searched_queries)})를 벡터 DB에서 조회",
    )
    task_history.append(next_task)

    msg = AIMessage(
        content=(
            f"[WEB SEARCH AGENT] 웹 검색 완료 (쿼리: {', '.join(searched_queries)}, "
            f"Chroma 적재 청크: {total_chunks}개). vector_search_agent로 조회를 넘깁니다."
        )
    )
    return {
        "messages": [msg],
        "task_history": task_history,
    }


def content_strategist(state: State) -> dict[str, Any]:
    """표준 템플릿과 피드백을 바탕으로 목차를 생성/수정하고 시스템 프롬프트를 고도화한다."""
    task_history = _verify_and_complete_task(state, "content_strategist")
    template_path = os.path.join(CURRENT_PATH, "templates", "outline_template.md")
    with open(template_path, "r", encoding="utf-8") as f:
        outline_template = f.read()

    outline = get_outline(CURRENT_PATH)
    user_request = state.get("user_request", "")
    review_feedback = state.get("review_feedback", "")
    references = state.get("references") or {"queries": [], "docs": []}

    base_prompt = state.get("strategist_system_prompt") or (
        "당신은 AI 기술 서적 전문 Content Strategist입니다. "
        "주어진 표준 템플릿과 참고자료(references)만을 근거로 논리적이고 실무적인 목차를 작성하세요. "
        "example.com 같은 더미 URL이나 대표 도메인 URL은 절대 사용하지 말고, "
        "반드시 references에 포함된 실제 전체 페이지 URL만 인용하세요."
    )
    if review_feedback:
        evolved_prompt = (
            f"{base_prompt}\n\n[누적 리뷰 반영 지침]\n"
            f"- 이전 리뷰 피드백을 반드시 해결하세요: {review_feedback[:500]}"
        )
    else:
        evolved_prompt = base_prompt

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "{system_prompt}"),
            (
                "human",
                "[표준 템플릿]\n{template}\n\n"
                "[사용자 요구사항]\n{user_request}\n\n"
                "[이전 목차]\n{outline}\n\n"
                "[리뷰어 피드백]\n{review_feedback}\n\n"
                "[참고자료]\n{references}\n\n"
                "위 템플릿의 구분자(:---OUTLINE STARTS HERE:---:, :---CHAPTER DIVIDER---:, -----: DONE :-----)를 "
                "정확히 준수하여 목차를 작성하고, 마지막에 목차 작성 후기를 남기세요.",
            ),
        ]
    )

    chain = prompt | llm
    gathered = ""
    for chunk in chain.stream(
        {
            "system_prompt": evolved_prompt,
            "template": outline_template,
            "user_request": user_request,
            "outline": outline,
            "review_feedback": review_feedback or "없음",
            "references": _format_references(references),
        }
    ):
        gathered += chunk.content if hasattr(chunk, "content") else str(chunk)

    save_outline(CURRENT_PATH, gathered)

    marker = "-----: DONE :-----"
    if marker in gathered:
        afterword = gathered.split(marker, 1)[1].strip()
    else:
        afterword = "목차 작성이 완료되었습니다."

    msg = AIMessage(content=f"[Content Strategist] 목차 작성 완료.\n{afterword}")
    return {
        "messages": [msg],
        "task_history": task_history,
        "strategist_system_prompt": evolved_prompt,
    }


def outline_reviewer(state: State) -> dict[str, Any]:
    """8개 기준에 따라 목차 품질, 근거, URL 유효성을 검수한다."""
    outline = get_outline(CURRENT_PATH)
    user_request = state.get("user_request", "")
    references = state.get("references") or {"queries": [], "docs": []}
    messages = state.get("messages", [])
    recent_msgs = "\n".join(
        f"- {getattr(m, 'content', str(m))[:200]}" for m in messages[-5:]
    )

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "당신은 AI 팀의 목차 리뷰어(Outline Reviewer)입니다. 작성된 목차(outline)를 아래 8개 기준으로 검토하고 문제점을 지적하세요:\n"
                "1. outline이 사용자의 요구사항을 충족시키는지 여부\n"
                "2. outline의 논리적인 흐름이 적절한지 여부\n"
                "3. 근거에 기반하지 않은 내용이 있는지 여부\n"
                "4. 주어진 참고자료(references)를 충분히 활용했는지 여부\n"
                "5. 참고자료가 충분한지, 혹은 잘못된 참고자료가 있는지 여부\n"
                "6. example.com 같은 더미 URL이 있는지 여부\n"
                "7. 실제 페이지 URL이 아닌 대표 URL로 되어 있는 경우 삭제해야 함 (어떤 URL이 삭제되어야 하는지 명시)\n"
                "8. 기타 리뷰 사항\n\n"
                "출력 형식에 반드시 아래 두 항목을 명시하세요:\n"
                "분석결과: outline이 사용자의 요구사항을 충족시키는지 여부\n"
                "제안사항: (vector_search_agent, communicator 중 어떤 agent를 호출할지)",
            ),
            (
                "human",
                "[사용자 요구사항]\n{user_request}\n\n"
                "[참고자료]\n{references}\n\n"
                "[검토할 목차]\n{outline}\n\n"
                "[최근 대화]\n{messages}",
            ),
        ]
    )

    chain = prompt | llm
    response = chain.invoke(
        {
            "user_request": user_request,
            "references": _format_references(references),
            "outline": outline,
            "messages": recent_msgs or "없음",
        }
    )
    review_feedback = response.content if hasattr(response, "content") else str(response)
    msg = AIMessage(content=f"[Outline Reviewer]\n{review_feedback}")

    return {
        "messages": [msg],
        "review_feedback": review_feedback,
    }


def communicator(state: State) -> dict[str, Any]:
    """사용자에게 진행 상황을 보고하고 supervisor_call_count를 0으로 리셋하며 최종 승인을 처리한다."""
    task_history = _verify_and_complete_task(state, "communicator")
    outline = get_outline(CURRENT_PATH)
    ai_recommendation = state.get("ai_recommendation", "")
    messages = state.get("messages", [])
    is_approved = bool(state.get("is_approved", False))

    last_human_text = ""
    for m in reversed(messages):
        if isinstance(m, HumanMessage):
            last_human_text = str(m.content).lower()
            break

    approval_keywords = ("승인", "확정", "approve", "좋습니다", "진행해", "출간 기획서")
    if not is_approved and any(kw in last_human_text for kw in approval_keywords):
        is_approved = True

    if is_approved:
        save_outline(CURRENT_PATH, outline)
        updated_state = dict(state)
        updated_state["is_approved"] = True
        updated_state["supervisor_call_count"] = 0
        updated_state["task_history"] = task_history
        save_state(CURRENT_PATH, updated_state)

        msg = AIMessage(
            content=(
                "[Communicator] 최종 목차가 승인되었습니다. "
                "출간 기획서 및 장별 집필 명세서 생성을 위해 book_proposal_generator로 이동합니다."
            )
        )
    else:
        msg = AIMessage(
            content=(
                f"[Communicator] 현재까지의 목차 작성 현황을 보고드립니다.\n"
                f"- AI 추천 방향: {ai_recommendation}\n"
                f"수정이 필요하면 피드백을 입력해 주시고, 확정하시려면 최종 목차 승인을 진행해 주세요."
            )
        )

    return {
        "messages": [msg],
        "task_history": task_history,
        "supervisor_call_count": 0,
        "is_approved": is_approved,
    }


def book_proposal_generator(state: State) -> dict[str, Any]:
    """최종 목차 승인 직후 출판사 투고용 출간 기획서와 장별 집필 명세서를 생성한다."""
    outline = get_outline(CURRENT_PATH)
    user_request = state.get("user_request", "")
    references = state.get("references") or {"queries": [], "docs": []}

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "당신은 IT 전문 출판사의 수석 편집자이자 베스트셀러 기획자입니다. "
                "최종 승인된 목차와 요구사항, 참고자료를 바탕으로 출판사 투고용 출간 기획서(Book Proposal)와 "
                "저자용 장별 집필 명세서를 마크다운으로 작성하세요. 반드시 아래 5개 섹션을 모두 포함해야 합니다:\n"
                "1. 가제 / 부제 제안 (복수 안 및 추천 안)\n"
                "2. 기획 의도 (집필 배경, 시장 필요성, 핵심 가치 제안)\n"
                "3. 타겟 독자 분석 (주/보조 독자층, 사전 지식 수준, 독자가 얻게 되는 변화)\n"
                "4. 경쟁 도서 비교표 (마크다운 표로 특징, 한계점, 본서의 차별화 포인트 정리)\n"
                "5. 장별 집필 명세서 (각 장/파트별 예상 페이지 수, 핵심 메시지, 필요한 도표/코드 예제, 집필 주의사항)",
            ),
            (
                "human",
                "[사용자 요구사항]\n{user_request}\n\n"
                "[최종 승인 목차]\n{outline}\n\n"
                "[참고자료]\n{references}",
            ),
        ]
    )

    chain = prompt | llm
    response = chain.invoke(
        {
            "user_request": user_request,
            "outline": outline,
            "references": _format_references(references),
        }
    )
    proposal_markdown = (
        response.content if hasattr(response, "content") else str(response)
    )

    saved_path = save_book_proposal(CURRENT_PATH, proposal_markdown)
    updated_state = dict(state)
    updated_state["book_proposal"] = proposal_markdown
    save_state(CURRENT_PATH, updated_state)

    msg = AIMessage(
        content=(
            f"[Book Proposal Generator] 출간 기획서 및 장별 집필 명세서 생성이 완료되었습니다.\n"
            f"저장 경로: {saved_path}"
        )
    )
    return {
        "messages": [msg],
        "book_proposal": proposal_markdown,
    }


def supervisor_router(state: State) -> str:
    """supervisor 이후 task_history[-1].agent 값에 따라 4개 에이전트로 분기한다."""
    return state["task_history"][-1].agent


def communicator_router(state: State) -> str:
    """communicator 이후 최종 승인 여부에 따라 book_proposal_generator 또는 END로 분기한다."""
    if state.get("is_approved", False):
        return "book_proposal_generator"
    return END


def build_graph(checkpointer=None):
    """8개 노드와 조건부 분기를 포함한 LangGraph 워크플로우를 컴파일한다."""
    builder = StateGraph(State)

    builder.add_node("business_analyst", business_analyst)
    builder.add_node("supervisor", supervisor)
    builder.add_node("vector_search_agent", vector_search_agent)
    builder.add_node("web_search_agent", web_search_agent)
    builder.add_node("content_strategist", content_strategist)
    builder.add_node("outline_reviewer", outline_reviewer)
    builder.add_node("communicator", communicator)
    builder.add_node("book_proposal_generator", book_proposal_generator)

    builder.add_edge(START, "business_analyst")
    builder.add_edge("business_analyst", "supervisor")
    builder.add_conditional_edges(
        "supervisor",
        supervisor_router,
        {
            "content_strategist": "content_strategist",
            "communicator": "communicator",
            "vector_search_agent": "vector_search_agent",
            "web_search_agent": "web_search_agent",
        },
    )
    builder.add_edge("content_strategist", "outline_reviewer")
    builder.add_edge("outline_reviewer", "business_analyst")
    builder.add_edge("web_search_agent", "vector_search_agent")
    builder.add_edge("vector_search_agent", "business_analyst")
    builder.add_conditional_edges(
        "communicator",
        communicator_router,
        {
            "book_proposal_generator": "book_proposal_generator",
            END: END,
        },
    )
    builder.add_edge("book_proposal_generator", END)

    return builder.compile(checkpointer=checkpointer)


def save_graph_image(graph) -> None:
    """컴파일된 그래프의 시각화 이미지(book_writer.png)를 저장한다."""
    try:
        png_bytes = graph.get_graph().draw_mermaid_png()
        img_path = os.path.join(CURRENT_PATH, "book_writer.png")
        with open(img_path, "wb") as f:
            f.write(png_bytes)
    except Exception:
        pass


def run_cli() -> None:
    """CLI 대화 루프를 실행한다."""
    validate_env()
    memory = MemorySaver()
    graph = build_graph(checkpointer=memory)
    save_graph_image(graph)

    config = {"configurable": {"thread_id": "cli-session-1"}}
    print("=== 협업형 목차 & 출간 기획서 생성 에이전트 (종료: exit/quit) ===")

    while True:
        user_input = input("\n사용자: ").strip()
        if user_input.lower() in {"exit", "quit"}:
            print("세션을 종료합니다.")
            break
        if not user_input:
            continue

        approve_flag = user_input.lower() in {"approve", "승인", "최종 승인"}
        result = graph.invoke(
            {
                "messages": [HumanMessage(content=user_input)],
                "is_approved": approve_flag,
            },
            config=config,
        )
        last_msg = result["messages"][-1]
        print(f"\nAI:\n{getattr(last_msg, 'content', str(last_msg))}")
        if result.get("is_approved"):
            print("\n[완료] ./outputs/book_proposal.md 파일이 생성되었습니다.")
            break


if __name__ == "__main__":
    run_cli()
