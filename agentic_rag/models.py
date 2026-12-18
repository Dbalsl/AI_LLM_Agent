from typing import Literal
from pydantic import BaseModel, Field


class Task(BaseModel):
    """에이전트 작업 할당 및 완료 상태를 추적하는 모델."""

    agent: Literal[
        "content_strategist",
        "communicator",
        "web_search_agent",
        "vector_search_agent",
    ] = Field(
        ...,
        description=(
            "작업을 수행할 에이전트 이름. "
            "content_strategist: 목차 기획/작성 및 수정, "
            "communicator: 사용자에게 진행 상황 보고 및 피드백/승인 요청, "
            "web_search_agent: 부족한 자료를 웹에서 검색해 벡터 DB에 적재, "
            "vector_search_agent: 벡터 DB에서 관련 자료 우선 검색"
        ),
    )
    done: bool = Field(default=False, description="작업 완료 여부")
    description: str = Field(..., description="에이전트가 수행할 구체적인 작업 설명")
    done_at: str = Field(default="", description="작업 완료 시각 (YYYY-MM-DD HH:MM:SS)")

    def to_dict(self) -> dict:
        """Task 객체를 직렬화 가능한 딕셔너리로 변환한다."""
        return {
            "agent": self.agent,
            "done": self.done,
            "description": self.description,
            "done_at": self.done_at,
        }


class BusinessAnalysisResult(BaseModel):
    """business_analyst 노드의 구조화된 분석 결과."""

    user_request: str = Field(
        ...,
        description="'- 목표: OOOO \\n 방법: OOOO' 형식의 현 시점 구체화된 요구사항",
    )
    ai_recommendation: str = Field(
        ...,
        description="AI 팀이 판단한 최적의 다음 단계 방향 및 사용자 제안 내용",
    )
