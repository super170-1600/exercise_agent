"""Realize a CompetitionContext as input text; never construct answer labels."""
from typing import Any, Callable

from .patterns import CompetitionContext
from .row_construction import render_row_blocks, row_text


def render_context(context: CompetitionContext, *,
                   competition_strategy: str = "row_concat",
                   rewrite_fn: Callable[[str, str], Any] | None = None) -> str:
    """Render target and other real records with their bindings intact.

    The extraction instruction remains a separate input. Callers must scope it
    to the target before pairing the resulting text with target-only Gold.
    Skipped contexts are not silently converted into successful competition.
    """
    if context.status != "ready":
        raise ValueError("COMPETITION_CONTEXT_NOT_READY")
    fields = context.metadata["structured_schema"]["fields"]
    blocks = [row_text(row, fields) for row in (context.target_record, *context.context_records)]
    return render_row_blocks(blocks, competition_strategy, rewrite_fn)
