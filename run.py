# /home/chenzc/project/paper_agent/run.py
# from paper_agent.main import main
from agent_framework.examples.run_paper_agent import main
import sys

if __name__ == "__main__":
    print("Currently using Python from:", sys.executable)
    main()