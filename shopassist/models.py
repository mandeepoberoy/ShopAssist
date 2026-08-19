"""Pydantic schemas shared across the agent, catalog, and tools."""

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field, field_validator


class Intensity(str, Enum):
    low = "low"
    medium = "medium"
    high = "high"


class UserProfile(BaseModel):
    gpu_intensity: Intensity = Field(alias="GPU intensity")
    display_quality: Intensity = Field(alias="Display quality")
    portability: Intensity = Field(alias="Portability")
    multitasking: Intensity = Field(alias="Multitasking")
    processing_speed: Intensity = Field(alias="Processing speed")
    budget: int = Field(ge=25000, description="Maximum budget in INR")

    model_config = {"populate_by_name": True}

    @field_validator("budget", mode="before")
    @classmethod
    def parse_budget(cls, value):
        if isinstance(value, str):
            digits = "".join(ch for ch in value if ch.isdigit())
            return int(digits) if digits else value
        return value

    def as_prompt_dict(self) -> dict:
        return {
            "GPU intensity": self.gpu_intensity.value,
            "Display quality": self.display_quality.value,
            "Portability": self.portability.value,
            "Multitasking": self.multitasking.value,
            "Processing speed": self.processing_speed.value,
            "Budget": self.budget,
        }


class LaptopFeatures(BaseModel):
    gpu_intensity: Intensity = Field(alias="GPU intensity")
    display_quality: Intensity = Field(alias="Display quality")
    portability: Intensity = Field(alias="Portability")
    multitasking: Intensity = Field(alias="Multitasking")
    processing_speed: Intensity = Field(alias="Processing speed")

    model_config = {"populate_by_name": True}


class LaptopMatch(BaseModel):
    brand: str
    model_name: str
    description: str
    price: int
    core: str
    display_size: str
    score: int
    search_query: str
    features: LaptopFeatures

    def display_name(self) -> str:
        return f"{self.brand} {self.model_name}".strip()


class VendorOffer(BaseModel):
    title: str
    url: str
    snippet: str = ""
    source: Optional[str] = None
