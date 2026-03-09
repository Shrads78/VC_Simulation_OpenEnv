# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Vc Gemini V0 Environment Client."""

from typing import Dict

from openenv.core.client_types import StepResult
from openenv.core.env_server.types import State
from openenv.core import EnvClient

try:
    from .models import VcGeminiV0Action, VcGeminiV0Observation
except ImportError:
    from models import VcGeminiV0Action, VcGeminiV0Observation


class VcGeminiV0Env(
    EnvClient[VcGeminiV0Action, VcGeminiV0Observation, State]
):
    """
    Client for the Vc Gemini V0 Environment.

    This client maintains a persistent WebSocket connection to the environment server,
    enabling efficient multi-step interactions with lower latency.
    Each client instance has its own dedicated environment session on the server.

    Example:
        >>> # Connect to a running server
        >>> with VcGeminiV0Env(base_url="http://localhost:8000") as client:
        ...     result = client.reset()
        ...     print(result.observation.echoed_message)
        ...
        ...     result = client.step(VcGeminiV0Action(message="Hello!"))
        ...     print(result.observation.echoed_message)

    Example with Docker:
        >>> # Automatically start container and connect
        >>> client = VcGeminiV0Env.from_docker_image("vc_gemini_v0-env:latest")
        >>> try:
        ...     result = client.reset()
        ...     result = client.step(VcGeminiV0Action(message="Test"))
        ... finally:
        ...     client.close()
    """

    def _step_payload(self, action: VcGeminiV0Action) -> Dict:
        """
        Convert VcGeminiV0Action to JSON payload for step message.
        """
        return {
            "action_type": action.action_type,
            "parameters": action.parameters,
        }

    def _parse_result(self, payload: Dict) -> StepResult[VcGeminiV0Observation]:
        """
        Parse server response into StepResult[VcGeminiV0Observation].
        """
        obs_data = payload.get("observation", {})
        observation = VcGeminiV0Observation(
            observation_text=obs_data.get("observation_text", ""),
            inbox=obs_data.get("inbox", []),
            data=obs_data.get("data", {}),
            done=payload.get("done", False),
            reward=payload.get("reward"),
            metadata=obs_data.get("metadata", {}),
        )

        return StepResult(
            observation=observation,
            reward=payload.get("reward"),
            done=payload.get("done", False),
        )

    def _parse_state(self, payload: Dict) -> State:
        """
        Parse server response into State object.

        Args:
            payload: JSON response from state request

        Returns:
            State object with episode_id and step_count
        """
        return State(
            episode_id=payload.get("episode_id"),
            step_count=payload.get("step_count", 0),
        )
