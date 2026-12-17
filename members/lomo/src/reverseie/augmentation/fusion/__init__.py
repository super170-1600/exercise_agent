"""Experiments applied after base TaskPair generation."""
from reverseie.core.contracts import FusionContext, FusionSample
from .base import FusionStrategy
from .field_fusion import FieldFusion
from .structured_fusion import StructuredCodeFusion
from .llm_fusion import LLMFusion
from .record_renderer import BaseRecordRenderer
from .scenarios import build_context
from .task_builder import build_fusion_task

__all__ = ["FusionSample", "FusionContext", "FusionStrategy", "FieldFusion", "StructuredCodeFusion",
           "LLMFusion", "BaseRecordRenderer", "build_context", "build_fusion_task"]
