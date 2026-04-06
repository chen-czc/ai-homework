"""Base skill class for Paper Agent.

All skills (Translator, Summarizer, Comparer, ChatBot) must inherit from BaseSkill.
"""

from abc import ABC, abstractmethod
from typing import List, Optional, Dict, Any
import logging

logger = logging.getLogger(__name__)


class BaseSkill(ABC):
    """Abstract base class for all skills.

    Skills are the core execution units that process papers.
    Each skill has a name, description, and an execute method.
    """

    def __init__(self, workspace_manager, llm_client):
        """Initialize the skill.

        Args:
            workspace_manager: Instance of WorkspaceManager for file operations
            llm_client: Instance of LLMClient for model interactions
        """
        self.workspace_manager = workspace_manager
        self.llm_client = llm_client

    @property
    @abstractmethod
    def name(self) -> str:
        """Return the skill name."""
        pass

    @property
    @abstractmethod
    def description(self) -> str:
        """Return a short description of what this skill does."""
        pass

    @abstractmethod
    def execute(self, paper_ids: List[str]) -> Dict[str, Any]:
        """Execute the skill on the given papers.

        Args:
            paper_ids: List of paper IDs to process

        Returns:
            Dictionary with execution results, including:
            - success: List of successfully processed paper IDs
            - failed: List of failed paper IDs with error messages
            - details: Optional dict with per-paper details
        """
        pass

    def _validate_paper_ids(self, paper_ids: List[str]) -> List[str]:
        """Validate that all paper IDs exist in the ledger.

        Args:
            paper_ids: List of paper IDs to validate

        Returns:
            Validated list of paper IDs (only existing ones)
        """
        ledger = self.workspace_manager.get_ledger()
        existing_ids = {p['paper_id'] for p in ledger}
        valid_ids = [pid for pid in paper_ids if pid in existing_ids]

        if len(valid_ids) != len(paper_ids):
            invalid = set(paper_ids) - existing_ids
            logger.warning(f"Some paper IDs don't exist: {invalid}")

        return valid_ids

    def _create_result_dict(self, success: List[str], failed: List[tuple]) -> Dict[str, Any]:
        """Create a standardized result dictionary.

        Args:
            success: List of successfully processed paper IDs
            failed: List of (paper_id, error_message) tuples

        Returns:
            Standardized result dictionary
        """
        return {
            'success': success,
            'failed': failed,
            'details': {}
        }
