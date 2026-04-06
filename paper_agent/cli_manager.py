"""CLI Manager for Paper Agent.

Handles user interaction, menu rendering, and command routing.
"""

import re
import logging
from typing import List, Dict, Optional

logger = logging.getLogger(__name__)


class CLIManager:
    """Manages the command-line interface."""

    def __init__(self, workspace_manager, skills: Dict[str, 'BaseSkill']):
        """Initialize the CLI manager.

        Args:
            workspace_manager: Instance of WorkspaceManager
            skills: Dictionary mapping skill names to skill instances
        """
        self.workspace_manager = workspace_manager
        self.skills = skills

    def show_header(self):
        """Display the application header."""
        print("=" * 60)
        print("  Paper Agent | Interactive Academic Assistant")
        print("=" * 60)

    def show_status(self, llm_client=None):
        """Display system status.

        Args:
            llm_client: Optional LLMClient instance
        """
        ledger = self.workspace_manager.get_ledger()
        print(f"\nWorkspace: {self.workspace_manager.workspace_root}")
        print(f"Total Papers: {len(ledger)}")

        if llm_client:
            online = llm_client.check_connection()
            status = "[Online]" if online else "[Offline]"
            print(f"LLM Status: {llm_client.config.model} {status}")
        print()

    def show_paper_list(self):
        """Display the list of papers with their status."""
        ledger = self.workspace_manager.get_ledger()

        if not ledger:
            print("No papers found in workspace.")
            return

        print("\n[Papers]")
        print("-" * 60)
        for i, paper in enumerate(ledger, 1):
            pid = paper['paper_id']
            en_status = "✓" if paper['has_en_md'] else "✗"
            zh_status = "✓" if paper['has_zh_md'] else "✗"
            summary_status = "✓" if paper['has_summary'] else "✗"

            print(f"[{i}] {pid}")
            print(f"    EN: {en_status} | ZH: {zh_status} | Summary: {summary_status}")
        print()

    def show_menu(self):
        """Display the main menu."""
        print("\n[Commands]")
        print("-" * 60)
        print("1. Translate  - Translate papers to Chinese")
        print("2. Summarize  - Generate paper summaries")
        print("3. Compare   - Compare multiple papers")
        print("4. Chat      - Ask questions about papers")
        print("5. Refresh   - Refresh paper list")
        print("q. Quit      - Exit the program")
        print()

    def get_user_input(self, prompt: str) -> str:
        """Get user input.

        Args:
            prompt: Prompt message

        Returns:
            User input string
        """
        return input(prompt).strip()

    def parse_paper_selection(self, input_str: str) -> List[str]:
        """Parse paper selection input.

        Supports:
        - Single number: "1"
        - Multiple numbers: "1,2,3"
        - Range: "1-3"
        - All: "all"
        - Pattern: "diffusion" (matches partial paper_id)

        Args:
            input_str: User input string

        Returns:
            List of paper IDs
        """
        input_str = input_str.strip().lower()
        ledger = self.workspace_manager.get_ledger()

        if not ledger:
            return []

        if input_str == "all":
            return [p['paper_id'] for p in ledger]

        # Check for pattern match
        if re.match(r'^[a-z0-9_-]+$', input_str):
            matches = [p['paper_id'] for p in ledger if input_str in p['paper_id'].lower()]
            if matches:
                return matches

        # Parse numbers
        paper_ids = []

        # Split by comma
        parts = input_str.split(',')
        for part in parts:
            part = part.strip()

            # Check for range
            if '-' in part:
                try:
                    start, end = part.split('-')
                    start_idx = int(start) - 1
                    end_idx = int(end) - 1

                    # Swap if range is reversed
                    if start_idx > end_idx:
                        start_idx, end_idx = end_idx, start_idx

                    # Clamp to valid range
                    start_idx = max(0, start_idx)
                    end_idx = min(len(ledger) - 1, end_idx)

                    for idx in range(start_idx, end_idx + 1):
                        paper_ids.append(ledger[idx]['paper_id'])
                except (ValueError, IndexError):
                    logger.warning(f"Invalid range: {part}")

            # Single number
            elif part.isdigit():
                idx = int(part) - 1
                if 0 <= idx < len(ledger):
                    paper_ids.append(ledger[idx]['paper_id'])

        return paper_ids

    def confirm_overwrite(self, paper_ids: List[str]) -> bool:
        """Confirm overwrite if files already exist.

        Args:
            paper_ids: List of paper IDs

        Returns:
            True if user confirms, False otherwise
        """
        for pid in paper_ids:
            paper = self.workspace_manager.get_paper_info(pid)
            if paper and paper.get('has_zh_md'):
                print(f"\nWarning: Chinese translation already exists for '{pid}'.")
                response = self.get_user_input("Overwrite? (y/N): ")
                return response.lower() == 'y'
        return True

    def show_results(self, results: Dict[str, any]):
        """Display operation results.

        Args:
            results: Result dictionary from skill execution
        """
        print("\n[Results]")
        print("-" * 60)

        success = results.get('success', [])
        failed = results.get('failed', [])

        if success:
            print(f"Success ({len(success)}):")
            for pid in success:
                print(f"  ✓ {pid}")

        if failed:
            print(f"\nFailed ({len(failed)}):")
            for pid, error in failed:
                print(f"  ✗ {pid}: {error}")

        if not success and not failed:
            print("No papers processed.")

        print()

    def run_main_loop(self):
        """Run the main interactive loop."""
        while True:
            self.show_header()
            self.show_status()
            self.show_paper_list()
            self.show_menu()

            choice = self.get_user_input("Select command: ").lower()

            if choice == 'q':
                print("\nGoodbye!")
                break

            elif choice == '5':  # Refresh
                self.workspace_manager.refresh_ledger()
                print("\nPaper list refreshed.")

            elif choice in ['1', '2', '3', '4']:
                skill_map = {
                    '1': self.skills.get('translate'),
                    '2': self.skills.get('summarize'),
                    '3': self.skills.get('compare'),
                    '4': self.skills.get('chat'),
                }

                skill = skill_map.get(choice)
                if not skill:
                    print(f"\nSkill not implemented: {choice}")
                    continue

                # Get paper selection
                selection = self.get_user_input(f"Select papers for {skill.description} (e.g., 1,2 or 1-3 or all): ")
                paper_ids = self.parse_paper_selection(selection)

                if not paper_ids:
                    print("\nNo valid papers selected.")
                    continue

                print(f"\nSelected papers: {', '.join(paper_ids)}")

                # Check for overwrite for translate
                if choice == '1':
                    if not self.confirm_overwrite(paper_ids):
                        print("Operation cancelled.")
                        continue

                # Execute skill
                print(f"\nExecuting {skill.description}...")
                try:
                    results = skill.execute(paper_ids)
                    self.show_results(results)
                except Exception as e:
                    print(f"\nError: {e}")

            else:
                print(f"\nInvalid command: {choice}")
