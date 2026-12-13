"""Registry of modular domain skills for the marketing allocation agent."""

from __future__ import annotations

from typing import Any

from google.genai import types

from skills import budget_allocation, creative_audit, experiment_design

SKILL_ORDER = (
    budget_allocation.SKILL_NAME,
    creative_audit.SKILL_NAME,
    experiment_design.SKILL_NAME,
)

SKILLS: dict[str, Any] = {
    budget_allocation.SKILL_NAME: budget_allocation,
    creative_audit.SKILL_NAME: creative_audit,
    experiment_design.SKILL_NAME: experiment_design,
}


def normalize_active_skills(active_skills: list[str] | None) -> list[str]:
    requested = set(active_skills or [])
    requested.add(budget_allocation.SKILL_NAME)
    return [name for name in SKILL_ORDER if name in requested]


def build_skill_instructions(active_skills: list[str] | None) -> str:
    ordered = normalize_active_skills(active_skills)
    return "\n\n".join(SKILLS[name].SKILL_INSTRUCTIONS for name in ordered)


def build_tool_declarations(active_skills: list[str] | None) -> list[types.FunctionDeclaration]:
    ordered = normalize_active_skills(active_skills)
    decls: list[types.FunctionDeclaration] = []
    for name in ordered:
        decls.extend(SKILLS[name].TOOL_DECLARATIONS)
    return decls
