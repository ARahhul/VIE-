"""Structured JSON output contract for the video-LLM reasoning pass.

Every claim is timestamp-cited and who/what/when/where/how — not a
free-form paragraph — so Phase 8's claim-verification pass can check each
one against the tracks/kinematics data the pipeline already trusts.
"""

from pydantic import BaseModel, Field, ValidationError, field_validator


class EventClaim(BaseModel):
    who: str = Field(description="checkable actor ID: 'ego vehicle', 'track_id=3 (car)' or 'untracked ...'")
    label: str | None = Field(
        default=None, description="what a reader would call the actor, e.g. 'white SUV', 'the camera car'"
    )
    what: str = Field(description="what happened, plain language")
    when_start_s: float
    when_end_s: float
    where: str = Field(description="spatial description, e.g. 'intersection, ego's lane'")
    how: str = Field(description="the mechanism/manner, plain language")
    evidence_frames_s: list[float] = Field(
        default_factory=list, description="timestamps of the sampled frames the claim was seen in"
    )
    confidence: str = Field(description="high | medium | low")
    grounded: bool = Field(default=True, description="set by claim verification, not the LLM")
    verification_note: str | None = Field(default=None, description="why verification failed; set by claim verification")


class Condition(BaseModel):
    """Something about the scene that may matter to whoever studies the event:
    a red light, a wet road, a parked truck in the way. Described, never blamed."""

    kind: str = Field(description="signals | road_layout | visibility | weather | obstruction | lane_position")
    what: str
    when_start_s: float
    when_end_s: float
    evidence_frames_s: list[float] = Field(default_factory=list)
    confidence: str = "low"
    grounded: bool = Field(default=True, description="set by claim verification, not the LLM")
    verification_note: str | None = None


class InvestigationNarrative(BaseModel):
    collision_observed: str = Field(default="uncertain", description="yes | no | uncertain")
    summary: str
    claims: list[EventClaim]
    conditions: list[Condition] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list, description="what the reader has to know about the text; not from the LLM")
    text_on_window_time: bool = Field(
        default=False, description="set by the backend: moments named in the text count from the start of the window"
    )

    @field_validator("conditions", mode="before")
    @classmethod
    def _keep_usable(cls, value):
        """The conditions are an extra. One that is malformed is left out,
        instead of costing the whole account of the event."""
        usable = []
        for item in value if isinstance(value, list) else []:
            try:
                usable.append(Condition.model_validate(item))
            except ValidationError:
                continue
        return usable
