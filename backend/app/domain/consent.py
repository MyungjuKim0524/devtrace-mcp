"""Split consent domain contract, legacy compatibility mapping, and profile policy adapter (P1)."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field

from app.core.config import Settings
from app.db.models import Project


class ConsentScope(StrEnum):
    """Granular consent scopes replacing single external_transfer_consent."""

    STORE_MASKED_EXCERPTS = "store_masked_excerpts"
    BUILDER_PROCESSING = "builder_processing"
    THIRD_PARTY_LLM = "third_party_llm"


class ConsentItem(BaseModel):
    """Single consent entry with scope, boolean value, and UTC timestamp."""

    scope: ConsentScope
    value: bool = False
    timestamp: datetime | None = None


class ConsentState(BaseModel):
    """Unified 3-way consent contract for a project."""

    store_masked_excerpts: ConsentItem = Field(
        default_factory=lambda: ConsentItem(scope=ConsentScope.STORE_MASKED_EXCERPTS)
    )
    builder_processing: ConsentItem = Field(
        default_factory=lambda: ConsentItem(scope=ConsentScope.BUILDER_PROCESSING)
    )
    third_party_llm: ConsentItem = Field(
        default_factory=lambda: ConsentItem(scope=ConsentScope.THIRD_PARTY_LLM)
    )

    @property
    def allows_store_masked_excerpts(self) -> bool:
        return self.store_masked_excerpts.value

    @property
    def allows_builder_processing(self) -> bool:
        return self.builder_processing.value

    @property
    def allows_third_party_llm(self) -> bool:
        return self.third_party_llm.value


class CapabilityRequirementInfo(BaseModel):
    capability: str
    label: str
    required_inputs: list[str]
    notes: str


class ProfileConsentPolicy(BaseModel):
    """Profile-driven processing, form, retention, and consent policy for UI/clients."""

    profile: Literal["local", "contest"]
    third_party_llm_enabled: bool
    llm_provider: str
    processing_actor: str
    processing_form: str
    retention_policy: str
    third_party_notice: str | None = None
    capability_requirements: list[CapabilityRequirementInfo]


def map_legacy_consent_scope(
    consent_scope: str | None,
    consent_at: datetime | None,
) -> ConsentState:
    """Conservatively map legacy (external_transfer_consent_at, consent_scope) to 3-way consent.

    Never promotes a legacy true to all three consents unless the legacy scope semantics
    actually covered them:
    - masked_minimal_excerpt: store=True, builder=False, third_party=True
    - contest_private_log: store=True, builder=True, third_party=True
    - public_github_git_only / unknown / None: all False
    """
    if consent_at is None:
        return ConsentState()

    scope = (consent_scope or "").strip()
    if scope == "masked_minimal_excerpt":
        return ConsentState(
            store_masked_excerpts=ConsentItem(
                scope=ConsentScope.STORE_MASKED_EXCERPTS, value=True, timestamp=consent_at
            ),
            builder_processing=ConsentItem(
                scope=ConsentScope.BUILDER_PROCESSING, value=False, timestamp=None
            ),
            third_party_llm=ConsentItem(
                scope=ConsentScope.THIRD_PARTY_LLM, value=True, timestamp=consent_at
            ),
        )
    if scope == "contest_private_log":
        return ConsentState(
            store_masked_excerpts=ConsentItem(
                scope=ConsentScope.STORE_MASKED_EXCERPTS, value=True, timestamp=consent_at
            ),
            builder_processing=ConsentItem(
                scope=ConsentScope.BUILDER_PROCESSING, value=True, timestamp=consent_at
            ),
            third_party_llm=ConsentItem(
                scope=ConsentScope.THIRD_PARTY_LLM, value=True, timestamp=consent_at
            ),
        )
    return ConsentState()


def resolve_project_consent(project: Project) -> ConsentState:
    """Read 3-way consent from a Project row, falling back to legacy columns for 1 release."""
    has_new_columns = (
        bool(getattr(project, "consent_to_store_masked_excerpts", False))
        or bool(getattr(project, "consent_to_builder_processing", False))
        or bool(getattr(project, "consent_to_third_party_llm", False))
        or getattr(project, "consent_to_store_masked_excerpts_at", None) is not None
        or getattr(project, "consent_to_builder_processing_at", None) is not None
        or getattr(project, "consent_to_third_party_llm_at", None) is not None
    )
    if has_new_columns:
        return ConsentState(
            store_masked_excerpts=ConsentItem(
                scope=ConsentScope.STORE_MASKED_EXCERPTS,
                value=bool(project.consent_to_store_masked_excerpts),
                timestamp=project.consent_to_store_masked_excerpts_at,
            ),
            builder_processing=ConsentItem(
                scope=ConsentScope.BUILDER_PROCESSING,
                value=bool(project.consent_to_builder_processing),
                timestamp=project.consent_to_builder_processing_at,
            ),
            third_party_llm=ConsentItem(
                scope=ConsentScope.THIRD_PARTY_LLM,
                value=bool(project.consent_to_third_party_llm),
                timestamp=project.consent_to_third_party_llm_at,
            ),
        )
    return map_legacy_consent_scope(project.consent_scope, project.external_transfer_consent_at)


def normalize_consent_inputs(
    *,
    consent_to_store_masked_excerpts: bool | None = None,
    consent_to_builder_processing: bool | None = None,
    consent_to_third_party_llm: bool | None = None,
    legacy_external_transfer_consent: bool | None = None,
    legacy_scope: str = "masked_minimal_excerpt",
    now: datetime | None = None,
) -> ConsentState:
    """Normalize new or legacy consent request fields into a ConsentState."""
    ts = now or datetime.now(UTC)
    any_new_given = any(
        val is not None
        for val in (
            consent_to_store_masked_excerpts,
            consent_to_builder_processing,
            consent_to_third_party_llm,
        )
    )
    if any_new_given:
        store_val = bool(consent_to_store_masked_excerpts)
        builder_val = bool(consent_to_builder_processing)
        third_val = bool(consent_to_third_party_llm)
        return ConsentState(
            store_masked_excerpts=ConsentItem(
                scope=ConsentScope.STORE_MASKED_EXCERPTS,
                value=store_val,
                timestamp=ts if store_val else None,
            ),
            builder_processing=ConsentItem(
                scope=ConsentScope.BUILDER_PROCESSING,
                value=builder_val,
                timestamp=ts if builder_val else None,
            ),
            third_party_llm=ConsentItem(
                scope=ConsentScope.THIRD_PARTY_LLM,
                value=third_val,
                timestamp=ts if third_val else None,
            ),
        )

    if legacy_external_transfer_consent is True:
        return map_legacy_consent_scope(legacy_scope, ts)

    return ConsentState()


def is_third_party_llm_active(settings: Settings) -> bool:
    """Return True iff feature flag (contest), provider, and API key are all active."""
    if settings.profile == "contest":
        return (
            settings.contest_llm_enabled
            and settings.llm_provider == "gemini_free"
            and bool(settings.llm_api_key.strip())
        )
    return settings.llm_provider == "gemini_free" and bool(settings.llm_api_key.strip())


def can_send_to_third_party_llm(
    settings: Settings,
    consent: ConsentState,
    *,
    has_quota: bool = True,
) -> bool:
    """Third-party transfer requires consent + feature flag + provider + key + quota."""
    return consent.allows_third_party_llm and is_third_party_llm_active(settings) and has_quota


def build_profile_consent_policy(settings: Settings) -> ProfileConsentPolicy:
    """Build profile-specific processing/retention/consent description for UI and clients.

    Never mentions Gemini/Google when third-party Gemini LLM is inactive.
    """
    third_party_active = is_third_party_llm_active(settings)

    if settings.profile == "contest":
        if third_party_active:
            actor = "빌더 에이전트 + 외부 무료 모델(Gemini)"
            third_party_notice: str | None = (
                "외부 무료 모델 전송이 활성화된 상태입니다. 동의 시 마스킹된 최소 발췌가 "
                "제3자 모델로 전송되며, 무료 티어 입력은 제공자 제품 개선·사람 검토에 "
                "쓰일 수 있습니다."
            )
        else:
            actor = "빌더 에이전트 (서버 제3자 LLM 비활성)"
            third_party_notice = None
        processing_form = (
            "원본 로그는 보관하지 않으며 민감정보 마스킹 후 발췌만 저장합니다. "
            "공개 저장소는 읽기 전용으로만 조회합니다."
        )
        retention_policy = (
            f"비공개 프로젝트 데이터는 {settings.private_project_retention_hours}시간 후 "
            "자동 영구 삭제되며, 삭제 도구로 즉시 삭제할 수 있습니다."
        )
    else:
        if third_party_active:
            actor = "로컬 분석 엔진 + 외부 무료 모델(Gemini)"
            third_party_notice = (
                "민감정보 마스킹 후 최소 발췌만 외부 모델로 전송합니다. 무료 티어 입력은 "
                "Google 제품 개선·사람 검토에 쓰일 수 있습니다."
            )
        elif settings.llm_provider == "mock":
            actor = "로컬 분석 엔진 (Mock 결정적 모드 · 외부 LLM 미전송)"
            third_party_notice = None
        else:
            actor = f"로컬 분석 엔진 ({settings.llm_provider})"
            third_party_notice = None

        processing_form = (
            "원본 저장소는 읽기 전용으로만 조회합니다. 대화 로그는 선택 입력이며 "
            "업로드 시 민감정보 스캔·마스킹된 발췌만 저장합니다."
        )
        retention_policy = (
            "프로젝트 데이터와 trace는 로컬 DB/디스크에 보관되며 프로젝트 삭제 시 "
            "즉시 영구 삭제됩니다."
        )

    capability_requirements = [
        CapabilityRequirementInfo(
            capability="STRUCTURE_QNA",
            label="구조 Q&A",
            required_inputs=["유효한 저장소(기준 커밋)"],
            notes="대화 로그 및 외부 전송 동의 없이도 실행 가능합니다.",
        ),
        CapabilityRequirementInfo(
            capability="ROLE_ATTRIBUTION",
            label="역할 분석",
            required_inputs=["검증된 대화 로그"],
            notes="Git author만으로 인간/AI 역할을 판정하지 않으며 로그가 필수입니다.",
        ),
        CapabilityRequirementInfo(
            capability="CROSS_VALIDATED_QNA",
            label="교차 검증 Q&A",
            required_inputs=["유효한 저장소(기준 커밋)", "검증된 대화 로그"],
            notes="대화 기록과 저장소 코드·커밋 근거를 함께 대조합니다.",
        ),
    ]

    return ProfileConsentPolicy(
        profile=settings.profile,
        third_party_llm_enabled=third_party_active,
        llm_provider=settings.llm_provider,
        processing_actor=actor,
        processing_form=processing_form,
        retention_policy=retention_policy,
        third_party_notice=third_party_notice,
        capability_requirements=capability_requirements,
    )
