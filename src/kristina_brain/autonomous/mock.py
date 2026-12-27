"""Offline subset of brain-core-embodiment-lab b24311ec, visual_sensor and joint_embodiment.
One encounter contains three detector readings and an independent pre-claim check.
No camera, identity, speech, service or hardware transport.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Annotated, Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, model_validator

from ..appraisal import Reaction
from ..provenance import OpaqueId

Reading = Literal["left", "center", "right", "absent", "ambiguous", "unavailable"]
Motion = Literal["nod", "look-left"]
Effect = Literal["seen", "not_seen", "unknown"]


class Input(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    id: str = Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,47}$")


class Example(Input):
    type: Literal["example"]
    action: Motion
    effect: Literal["seen", "not_seen"]


class Encounter(Input):
    type: Literal["encounter"]
    samples: tuple[Reading, Reading, Reading, Reading]


class Feedback(Input):
    type: Literal["feedback"]
    command_id: str = Field(pattern=r"^c-[0-9a-f]{32}$")
    effect: Effect


class Tick(Input):
    type: Literal["tick"]


LabExpectation = Annotated[str, Field(max_length=96, pattern=r"^(lab|exp02)\.[a-zA-Z0-9][a-zA-Z0-9_.:-]*$")]


class Availability(BaseModel):
    """The host observed access to a previously observed object. No outcome is implied."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    event_id: str = Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,47}$")
    available: bool = Field(strict=True)


class Observation(Input):
    """A local lab stimulus. Motor predictions have a separate namespace and feedback path."""

    type: Literal["lab_observation"]
    text: str = Field(max_length=4096, pattern=r"\S")
    reaction: Reaction = "neutral"
    intensity: float = Field(default=0.0, strict=True, ge=0, le=1, allow_inf_nan=False)
    cues: tuple[OpaqueId, ...] = Field(default=(), max_length=16)
    expectation: LabExpectation | None = None
    resolves: LabExpectation | None = None
    availability: Availability | None = None

    place: OpaqueId | None = None
    objects: tuple[OpaqueId, ...] = Field(default=(), max_length=8)
    consequence_of: str | None = Field(default=None, pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,47}$")

    experience_of: str | None = Field(default=None, pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,47}$")
    contact_turns: int | None = Field(default=None, ge=0, le=8, strict=True)

    def journal_json(self) -> str:
        # Keep replay requests from earlier releases byte-for-byte comparable.
        skip = {k for k in ("availability", "objects", "consequence_of", "experience_of", "place") if not getattr(self, k)}
        if self.contact_turns is None:
            skip.add("contact_turns")
        else:
            skip.update(("reaction", "intensity"))
        return self.model_dump_json(exclude=skip)

    @model_validator(mode="after")
    def _single_transition(self) -> Self:
        if "objects" in self.model_fields_set and (not self.objects or len(set(self.objects)) != len(self.objects)):
            raise ValueError("Use one to eight distinct objects")
        if self.place and not self.objects:
            raise ValueError("Only a visible object scene can supply a place")
        if self.objects and (self.reaction != "neutral" or self.intensity != 0):
            raise ValueError("An object presentation must be neutral")
        if "contact_turns" in self.model_fields_set:
            if self.contact_turns is None or not self.consequence_of or {"reaction", "intensity"} & self.model_fields_set:
                raise ValueError("Link a measured contact to one presentation without an appraisal")
        elif not self.objects and not {"reaction", "intensity"} <= self.model_fields_set:
            raise ValueError("Specify a reaction and intensity for non-object observations")
        if self.consequence_of and (self.reaction in ("curiosity", "concern") or (self.reaction == "neutral") != (self.intensity == 0)):
            raise ValueError("An outcome needs a signed appraisal or explicit neutrality")
        if self.experience_of and (self.reaction == "neutral") != (self.intensity == 0):
            raise ValueError("Use a nonzero reaction or explicit neutrality for a linked response")
        if (self.objects or self.consequence_of or self.experience_of) and self.cues:
            raise ValueError("Object learning does not accept additional cues")
        if bool(self.objects) + sum(x is not None for x in (
            self.expectation, self.resolves, self.availability, self.consequence_of, self.experience_of,
        )) > 1:
            raise ValueError("Use a separate observation for each transition")
        return self


Event = Example | Encounter | Feedback | Tick | Observation
parse: TypeAdapter[Event] = TypeAdapter(Annotated[Event, Field(discriminator="type")])


class Region(StrEnum):
    LEFT = "left"
    CENTER = "center"
    RIGHT = "right"


@dataclass(frozen=True)
class Sample:
    region: Region | None = None
    # "single" is a detector result, not an identification of a person.
    quality: str = "unknown"  # single, no_detection, ambiguous, unavailable

    def __post_init__(self) -> None:
        if self.quality not in {"single", "no_detection", "ambiguous", "unavailable", "unknown"}:
            raise ValueError("unknown camera quality")
        if self.region is not None and not isinstance(self.region, Region):
            raise ValueError("invalid camera region")
        if (self.quality == "single") != isinstance(self.region, Region):
            raise ValueError("only one detected face can have a region")


@dataclass(frozen=True)
class Transition:
    frame: int
    region: Region | None
    kind: str  # detected, withdrawn
    reason: str


class StableObservation:
    """Require N consecutive matching detections; withdraw immediately on uncertainty."""

    def __init__(self, hits: int = 3):
        if type(hits) is not int or hits < 2:
            raise ValueError("at least two matching samples required")
        self.hits = hits
        self.frame = 0
        self.current: Region | None = None
        self.candidate: Region | None = None
        self.count = 0

    def update(self, sample: Sample) -> Transition | None:
        self.frame += 1
        region = sample.region if sample.quality == "single" else None
        if self.current is not None and region != self.current:
            self.current = None
            self.candidate = region
            self.count = 1 if region else 0
            return Transition(self.frame, None, "withdrawn", "region_changed" if region else sample.quality)
        if region is None:
            self.candidate = None
            self.count = 0
            return None
        if region == self.current:
            return None
        if region != self.candidate:
            self.candidate, self.count = region, 1
        else:
            self.count += 1
        if self.count >= self.hits:
            self.current = region
            return Transition(self.frame, region, "detected", "stable_single_detection")
        return None


def detect(event: Encounter) -> tuple[bool, bool]:
    tracker = StableObservation()
    for index, value in enumerate(event.samples):
        reading = (
            Sample(Region(value), "single")
            if value in ("left", "center", "right")
            else Sample(quality="no_detection" if value == "absent" else value)
        )
        tracker.update(reading)
        if index == 2 and tracker.current is None:
            return False, False
    return True, tracker.current is not None


# Keep the original metrics and tie-break of the embodiment lab.
METRICS = {"nod": "visible-nod", "look-left": "visual-attention"}
KEYS = {"nod": "nod-effect", "look-left": "gaze-effect"}
TARGET = {"subject": "mock-detector", "relation": "presence", "value": "stable"}
OUTCOMES = {"seen": "occurred", "not_seen": "did_not_occur", "unknown": "withdrawn"}


def menu(deadline: int, achieved: str | None = None) -> list[dict[str, Any]]:
    return [
        {
            "metric": METRICS[name],
            "level": int(name == achieved),
            "keys": [key],
            "value": 4.0,
            "deadline": deadline,
            "actions": [{"name": name, "cost": 1.0, "limit": 1, "requires": [TARGET]}],
        }
        for name, key in KEYS.items()
    ]


def render(claim: dict[str, Any]) -> dict[str, Any]:
    # Only newly issued Core commands. A plan or a stored receipt cannot reach the body.
    command = claim.get("command")
    if claim.get("applied") is not True or not command or claim.get("status") != "claimed":
        raise ValueError("Expected a fresh command")
    cid = command["command_id"]
    if command["action"] == "nod":
        return {"command_id": cid, "status": "completed", "started": True, "ended": True}
    if command["action"] == "look-left":
        return {"command_id": cid, "status": "target_confirmed", "gaze": [-0.3, 0.0, 1.0]}
    raise ValueError("Unsupported mock command")
