"""Paper Agent - Interactive Academic Assistant.

Main entry point for the application.
"""

import logging
import sys
from pathlib import Path

from .llm_client import LLMClient, LLMConfig
from .workspace_manager import WorkspaceManager
from .cli_manager import CLIManager
from .skills.translator import TranslatorSkill
from .skills.summarizer import SummarizerSkill
from .skills.comparer import ComparerSkill
from .skills.chat_bot import ChatBotSkill


def setup_logging(level=logging.INFO):
    """Setup logging configuration.

    Args:
        level: Logging level (default: INFO)
    """
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )


def main():
    """Main entry point."""
    setup_logging()
    logger = logging.getLogger(__name__)

    # Parse command line arguments
    workspace_path = 'paper_agent/papers'
    if len(sys.argv) > 1:
        workspace_path = sys.argv[1]

    logger.info(f"Paper Agent starting...")
    logger.info(f"Workspace: {workspace_path}")

    # Initialize workspace manager
    workspace_manager = WorkspaceManager(workspace_path)

    # Initialize LLM client
    llm_config = LLMConfig(
        base_url="http://localhost:11434/v1",
        model="qwen3.5-moe-128k:35b",
        timeout=600,
        max_retries=3,
        retry_delay=2.0,
    )
    llm_client = LLMClient(llm_config)

    # Check LLM connection
    if not llm_client.check_connection():
        print("\nWarning: Could not connect to Ollama server.")
        print("Please make sure Ollama is running:")
        print("  $ ollama serve")
        response = input("\nContinue anyway? (y/N): ")
        if response.lower() != 'y':
            print("Exiting...")
            return

    # Initialize skills
    skills = {
        'translate': TranslatorSkill(workspace_manager, llm_client),
        'summarize': SummarizerSkill(workspace_manager, llm_client),
        'compare': ComparerSkill(workspace_manager, llm_client),
        'chat': ChatBotSkill(workspace_manager, llm_client),
    }

    # Initialize CLI manager
    cli = CLIManager(workspace_manager, skills)

    # Run main loop
    try:
        cli.run_main_loop()
    except KeyboardInterrupt:
        print("\n\nInterrupted by user.")
        logger.info("Program interrupted")
    except Exception as e:
        logger.exception(f"Unexpected error: {e}")
        print(f"\nError: {e}")


if __name__ == '__main__':
    main()
