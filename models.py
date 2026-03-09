from typing import Dict, Any

from pydantic import Field

from openenv.core.env_server.types import Action, Observation


class VcGeminiV0Action(Action):
    """Action for the Multi-Agent VC Negotiator (V0 Curriculum)."""
    action_type: str = Field(..., description="Type of action: 'read_file', 'invest', 'wait'")
    parameters: Dict[str, Any] = Field(default_factory=dict, description="Parameters for the specific action type.")


class VcGeminiV0Observation(Observation):
    """Observation from the VC Environment (V0 Curriculum)."""
    observation_text: str = Field(..., description="The immediate result or narrative of your action.")
    inbox: list = Field(default_factory=list, description="Any new emails or messages received in your inbox this turn.")
    data: Dict[str, Any] = Field(default_factory=dict, description="Structured data returned (e.g. file contents).")
