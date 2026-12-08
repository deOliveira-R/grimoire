"""E0 persona prompts: researchers asking questions about a topic seed (D57).

One prompt per (topic seed, persona). The same text goes to every model family, so
differences between Claude, GPT and Grok come from the models, not the prompts.

A persona combines a role, an expertise level and a question style. Each persona
writes questions at three levels of obscurity, each with a reworded version that
shares no technical terms with the original.

Personas see a topic seed (a few related paper titles), never the passages that
answer their questions.
"""

from __future__ import annotations

import itertools
import random
from dataclasses import dataclass

ROLES = (
    "reactor physicist",
    "thermal-hydraulics engineer",
    "materials scientist",
    "safety analyst",
    "fuel-cycle and waste specialist",
    "regulator",
    "simulation code developer",
    "experimentalist",
)
EXPERTISE = ("graduate student", "practising engineer", "senior expert")
STYLES = (
    "looking up a specific fact or value",
    "comparing methods or approaches",
    "finding a dataset, benchmark or validation case",
    "getting an overview of a topic",
)
LEVELS = ("common", "specialist", "edge_case")
QUESTIONS_PER_LEVEL = 2

SYSTEM = (
    "You role-play a researcher using a literature search system over nuclear engineering "
    "journals. You write the questions that researcher would type into it. Write only "
    "questions; never answer them. Use no tools."
)

SCHEMA = {
    "type": "object",
    "properties": {
        "questions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "level": {"type": "string", "enum": list(LEVELS)},
                    "question": {"type": "string"},
                    "reworded": {"type": "string"},
                    "intent": {"type": "string"},
                },
                "required": ["level", "question", "reworded", "intent"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["questions"],
    "additionalProperties": False,
}


@dataclass(frozen=True)
class Persona:
    role: str
    expertise: str
    style: str


def personas_for(n: int, seed: int = 0) -> list[Persona]:
    """n personas covering the roles evenly; expertise and style vary within each role.

    Roles cycle in a seeded order, so every role appears before any repeats; drawing
    the whole grid at random can give one role half of a small run.
    """
    rng = random.Random(seed)
    roles = list(ROLES)
    rng.shuffle(roles)
    combos = list(itertools.product(EXPERTISE, STYLES))
    rng.shuffle(combos)
    return [Persona(roles[i % len(roles)], *combos[(i * 5) % len(combos)]) for i in range(n)]


def user_prompt(persona: Persona, titles: tuple[str, ...]) -> str:
    listed = "\n".join(f"- {t}" for t in titles)
    article = "an" if persona.role[0] in "aeiou" else "a"
    return f"""You are a {persona.expertise} working as {article} {persona.role}. Right now you are \
{persona.style}.

The area you are interested in is the one these recent papers belong to:
{listed}

Write the questions you would actually type into the search system. Don't restate these \
titles; ask what you would want to find out in this area.

Write {QUESTIONS_PER_LEVEL} questions at each of three levels:
- "common": what anyone working in this area would ask;
- "specialist": a detail that only someone deep in the subject would think to ask;
- "edge_case": an obscure, unusual or corner-case question.

For every question also give:
- "reworded": the same information need, phrased so that it shares no technical terms or \
acronyms with the question (describe the idea instead of naming it);
- "intent": one sentence on what an answer would let you do.

Ask as this person would, at their level of knowledge. A graduate student may be vague or \
use basic terms; a senior expert is precise."""
