from .audio_agent import AudioAgent
from .base import Agent, Ctx, TaskError
from .insight_agent import InsightAgent
from .retrieval_agent import RetrievalAgent
from .structure_agent import StructureAgent
from .translation_agent import TranslationAgent

AGENTS: dict[str, Agent] = {a.id: a for a in (AudioAgent(), StructureAgent(), InsightAgent(), TranslationAgent(), RetrievalAgent())}

AGENT_INFO = {
    "orchestrator": {"name": "Orchestrator", "role": "Understands the request, plans a task graph, delegates, monitors, adapts and evaluates."},
    **{a.id: {"name": a.name, "role": a.role} for a in AGENTS.values()},
}
