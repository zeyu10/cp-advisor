"""Pydantic request / response models for the FastAPI backend."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class PredictRequest(BaseModel):
    """POST /predict payload.  The first six fields match the sample in the plan."""
    model_config = ConfigDict(extra="ignore")

    user_rating: float = Field(..., ge=0, le=4500, description="User's current Codeforces rating")
    problem_rating: float = Field(..., ge=0, le=4500, description="Public problem difficulty rating")
    tag: str = Field(..., min_length=1, description="Target algorithm/topic tag, e.g. 'dynamic programming'")
    user_tag_acceptance_rate: float | None = Field(None, ge=0, le=1, description="Historical acceptance rate on this tag")
    user_tag_attempt_count: float | None = Field(None, ge=0, description="Prior submissions on this tag")
    user_overall_acceptance_rate: float | None = Field(None, ge=0, le=1, description="Overall historical acceptance rate")

    # Optional context (defaults derived from the user profile when `handle` is supplied)
    handle: str | None = Field(None, description="Codeforces handle for optional profile enrichment")
    tags: list[str] | None = Field(None, description="All topic tags of the problem (multi-hot encoding)")
    user_max_rating: float | None = Field(None, ge=0, le=4500)
    user_contest_participation: float | None = Field(None, ge=0)
    problem_solved_count: float | None = Field(None, ge=0)
    days_since_last_practice: float | None = Field(None, ge=0)
    problem_num_tags: float | None = Field(None, ge=0)
    problem_key: str | None = None
    problem_name: str | None = None
    persist: bool = Field(True, description="Store the prediction record in MongoDB")
    source: Literal["api", "agent", "frontend"] = "api"


class PredictResponse(BaseModel):
    success_probability: float = Field(..., ge=0, le=1)
    recommendation: str = Field(..., description="Suitable | Challenging | Too Difficult | Too Easy")
    confidence: Literal["High", "Medium", "Low"]
    model_version: str
    # Explanatory metadata (additional to the four fields in the plan example)
    prediction_id: str | None = None
    cold_start: bool = False
    low_confidence_tag: bool = False
    resolved_tag: str | None = None
    profile_used: bool = False
    warnings: list[str] = Field(default_factory=list)
    features_used: dict[str, Any] = Field(default_factory=dict)
    created_at: str | None = None


class RAGQueryRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=2000)
    top_k: int = Field(5, ge=1, le=10)
    tag: str | None = Field(None, description="Optional algorithm tag used to boost tag-relevant passages")
    use_llm: bool = Field(True, description="Use Gemini for answer generation (falls back to extractive mode)")
    persist: bool = True


class Citation(BaseModel):
    index: int
    chunk_id: str
    title: str
    section: str
    source_url: str
    license: str | None = None
    score: float


class RetrievedChunk(BaseModel):
    chunk_id: str
    title: str
    section: str
    source_url: str
    license: str | None = None
    tags: list[str] = Field(default_factory=list)
    score: float
    text: str


class RAGQueryResponse(BaseModel):
    query_id: str | None = None
    question: str
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    retrieved: list[RetrievedChunk] = Field(default_factory=list)
    llm_mode: str = "offline_extractive"
    grounded: bool = True
    abstained: bool = False
    latency_ms: int = 0
    created_at: str | None = None


class AgentChatRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    message: str | None = Field(None, description="Optional free-text request, e.g. 'Recommend 3 dp problems for handle X rated 1800'")
    handle: str | None = Field(None, description="Codeforces handle (optional; enables profile lookup)")
    target_tag: str | None = Field(None, description="Target algorithm tag, e.g. 'dynamic programming'")
    user_rating: float | None = Field(None, ge=0, le=4500)
    difficulty_min: int | None = Field(None, ge=0, le=4500)
    difficulty_max: int | None = Field(None, ge=0, le=4500)
    daily_problems: int = Field(3, ge=1, le=6, description="Number of problems for the study plan")
    top_k: int = Field(5, ge=1, le=10, description="Number of ranked recommendations to return")
    goal: str | None = Field(None, max_length=500)
    save_plan: bool = Field(True, description="Action tool: save the generated study plan to MongoDB")
    generate_report: bool = Field(True, description="Action tool: generate a Markdown practice report")
    knowledge_question: str | None = Field(None, description="Optional specific question for the RAG tool")
    use_llm: bool = Field(True, description="Allow Gemini planning/synthesis (falls back to offline rules)")

    @field_validator("target_tag")
    @classmethod
    def _strip_tag(cls, v: str | None) -> str | None:
        return v.strip() if isinstance(v, str) and v.strip() else None


class ToolCallRecord(BaseModel):
    step: int
    tool: str
    category: str
    input_summary: str
    output_summary: str
    status: str = "ok"
    duration_ms: int = 0
    timestamp: str


class RecommendedProblem(BaseModel):
    rank: int
    problem_key: str
    contest_id: int | None = None
    problem_index: str | None = None
    name: str
    url: str
    rating: int | None = None
    tags: list[str] = Field(default_factory=list)
    primary_tag: str | None = None
    success_probability: float
    recommendation: str
    confidence: str
    reason: str
    in_study_plan: bool = False


class KnowledgeSummary(BaseModel):
    question: str
    answer: str
    llm_mode: str
    citations: list[Citation] = Field(default_factory=list)


class StudyPlanSummary(BaseModel):
    plan_id: str
    user_id: str
    title: str
    target_tag: str | None = None
    daily_problems: int
    days: int
    items: list[dict[str, Any]] = Field(default_factory=list)
    schedule: list[dict[str, Any]] = Field(default_factory=list)
    created_at: str | None = None


class ReportSummary(BaseModel):
    report_id: str
    plan_id: str | None = None
    title: str
    markdown: str
    created_at: str | None = None


class AgentChatResponse(BaseModel):
    run_id: str
    user_id: str
    status: str = "completed"
    llm_mode: str = "offline_rules"
    request: dict[str, Any]
    user_context: dict[str, Any] = Field(default_factory=dict)
    plan_steps: list[dict[str, Any]] = Field(default_factory=list)
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)
    recommendations: list[RecommendedProblem] = Field(default_factory=list)
    knowledge: KnowledgeSummary | None = None
    study_plan: StudyPlanSummary | None = None
    report: ReportSummary | None = None
    answer: str
    warnings: list[str] = Field(default_factory=list)
    created_at: str | None = None
    latency_ms: int = 0


class PlanCreateRequest(BaseModel):
    user_id: str = Field(..., min_length=1)
    title: str = "Study plan"
    target_tag: str | None = None
    daily_problems: int = Field(3, ge=1, le=10)
    days: int = Field(7, ge=1, le=30)
    items: list[dict[str, Any]] = Field(default_factory=list)
    notes: str | None = None


class FeedbackRequest(BaseModel):
    user_id: str = Field(..., min_length=1)
    plan_id: str | None = None
    run_id: str | None = None
    rating: int = Field(..., ge=1, le=5, description="1 (poor) to 5 (excellent)")
    comment: str | None = Field(None, max_length=2000)


class QuestionQuery(BaseModel):
    tag: str | None = None
    min_rating: int | None = Field(None, ge=0)
    max_rating: int | None = Field(None, ge=0)
    search: str | None = None
    limit: int = Field(20, ge=1, le=100)
