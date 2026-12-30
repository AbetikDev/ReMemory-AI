"""Pydantic v2 request and response schemas for `/api/v1`."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator


class ProjectCreate(BaseModel):
    title: str = Field(..., min_length=1, max_length=100)
    domain: Literal["mosaic", "building"] = "mosaic"
    source_note: str = Field(default="", max_length=500)

    @field_validator("title")
    @classmethod
    def title_must_not_be_blank(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("Назва проєкту не може бути порожньою")
        return cleaned


class PlaneCreate(BaseModel):
    label: str = Field(..., min_length=1, max_length=40)
    polygon_xy: list[list[float]] = Field(..., min_length=4)
    revision: int = Field(..., ge=1)


class FragmentPlaneUpdate(BaseModel):
    plane_id: str = Field(..., min_length=1)
    revision: int = Field(..., ge=1)


class JobCreate(BaseModel):
    method: Literal["auto", "sift", "disk_lightglue"] = "auto"
    revision: int = Field(..., ge=1)


class DecisionCreate(BaseModel):
    action: Literal["confirm", "reject", "reopen", "undo"]
    revision: int = Field(..., ge=1)
    match_id: str | None = None
    final_H: list[list[float]] | None = None
    origin: Literal["ai_confirmed", "manual_adjusted", "manual_placed", "system"] | None = None
    reason: str = Field(default="", max_length=500)
    # Required when the confirmed area overlaps another fragment by more than 5% (TZ 10.3)
    overlap_note: str = Field(default="", max_length=400)


class QuarantineReviewRequest(BaseModel):
    revision: int = Field(..., ge=1)
    reason: str = Field(..., min_length=3, max_length=500)
    source_note: str = Field(default="", max_length=500)


class ScaleUpdate(BaseModel):
    revision: int = Field(..., ge=1)
    points_xy: list[tuple[float, float]] = Field(..., min_length=2, max_length=2)
    length_m: float = Field(..., gt=0, le=10_000, allow_inf_nan=False)
    source_note: str = Field(default="", max_length=300)


class WorkAreaUpdate(BaseModel):
    revision: int = Field(..., ge=1)
    polygon_xy: list[tuple[float, float]] = Field(..., min_length=4, max_length=400)


class LayersUpdate(BaseModel):
    revision: int = Field(..., ge=1)
    fact_enabled: bool = True
    fact_opacity: float = Field(default=1.0, ge=0.0, le=1.0)
    loss_audit_enabled: bool = True
    loss_audit_opacity: float = Field(default=0.85, ge=0.0, le=1.0)
    hypothesis_enabled: bool = False
    hypothesis_opacity: float = Field(default=0.45, ge=0.0, le=1.0)
    hypothesis_method: Literal["lines", "archive", "symmetry", "ai"] = "lines"


class NeighbourDecision(BaseModel):
    revision: int = Field(..., ge=1)
    fragment_a: str
    fragment_b: str
    action: Literal["confirm", "reject", "clear"]
