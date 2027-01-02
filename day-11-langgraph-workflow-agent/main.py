"""Start, inspect, and resume local LangGraph workflows from PowerShell."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from uuid import uuid4

from dotenv import load_dotenv
from google import genai
from langgraph.types import Command

from checkpointer import list_workflows, open_checkpointer
from graph import build_graph
from state import WorkflowState
from tools import LocalTools

HERE = Path(__file__).resolve().parent
CHECKPOINT_DB = HERE / "data" / "workflow_checkpoints.sqlite3"
WORKFLOW_MEMORY_DB = HERE / "data" / "workflow_memories.sqlite3"
DAY9_MEMORY_DB = HERE.parent / "day-09-persistent-memory-agent" / "data" / "agent_memory.sqlite3"
DOCUMENTS_DIR = HERE / "documents"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    start = commands.add_parser("start", help="start a new workflow")
    start.add_argument("objective")
    status = commands.add_parser("status", help="inspect a saved workflow")
    status.add_argument("workflow_id")
    resume = commands.add_parser("resume", help="resume a workflow paused for approval")
    resume.add_argument("workflow_id")
    choice = resume.add_mutually_exclusive_group(required=True)
    choice.add_argument("--approve", action="store_true")
    choice.add_argument("--reject", action="store_true")
    commands.add_parser("list", help="list saved workflows")
    return parser


def _print_state(value: dict) -> None:
    try:
        state = WorkflowState.model_validate(value)
    except Exception:
        print("Saved workflow state is malformed and cannot be displayed safely.")
        return
    print(f"Workflow: {state.workflow_id}")
    print(f"Objective: {state.objective}")
    print(f"Approval: {state.approval_status}")
    print(f"Progress: {len(state.completed_steps)} completed; step index {state.current_step}; {state.execution_steps}/10 execution attempts")
    if state.pending_action is not None:
        print("Pending action:")
        print(f"  Tool: {state.pending_action.tool}")
        print(f"  Description: {state.pending_action.description}")
        print(f"  Arguments: {state.pending_action.arguments}")
    if state.error:
        print(f"Error: {state.error}")
    if state.final_result:
        print(f"Result: {state.final_result}")


def _print_invocation(result: dict, workflow_id: str) -> None:
    if result.get("__interrupt__"):
        state = WorkflowState.model_validate({key: value for key, value in result.items() if key != "__interrupt__"})
        print("Workflow paused. Approval is required before the pending action can run.")
        print(f"Workflow ID: {workflow_id}")
        _print_state(state.model_dump(mode="json"))
        print(f"Resume with: python .\\day-11-langgraph-workflow-agent\\main.py resume {workflow_id} --approve")
        print(f"Reject with: python .\\day-11-langgraph-workflow-agent\\main.py resume {workflow_id} --reject")
        return
    if result:
        _print_state(result)


def main() -> int:
    args = _parser().parse_args()
    with open_checkpointer(CHECKPOINT_DB) as saver:
        tools = LocalTools(DOCUMENTS_DIR, WORKFLOW_MEMORY_DB, DAY9_MEMORY_DB)
        needs_model = args.command in {"start", "resume"}
        client = None
        model = "gemini-3.5-flash-lite"
        if needs_model:
            load_dotenv(HERE.parent / ".env")
            api_key = os.getenv("GEMINI_API_KEY", "").strip()
            model = os.getenv("GEMINI_MODEL", model).strip()
            if not api_key:
                print("GEMINI_API_KEY is missing. Set it in the repository-root .env file.")
                return 1
            if not model:
                print("GEMINI_MODEL cannot be blank.")
                return 1
            try:
                client = genai.Client(api_key=api_key)
            except Exception as error:
                print(f"Gemini client initialization failed ({type(error).__name__}); credential details were withheld.")
                return 1
        graph = build_graph(saver, client, model, tools)
        try:
            if args.command == "list":
                rows = list_workflows(saver)
                if not rows:
                    print("No saved workflows.")
                for row in rows:
                    print(f"{row['workflow_id']} | {row['approval_status']} | {row['completed_steps']} completed | {row['objective']}")
                return 0
            workflow_config = {"configurable": {"thread_id": args.workflow_id if args.command != "start" else str(uuid4())}}
            if args.command == "status":
                snapshot = graph.get_state(workflow_config)
                if not snapshot.values:
                    print("Workflow not found.")
                    return 1
                _print_state(snapshot.values)
                if snapshot.next:
                    print("Next graph node(s): " + ", ".join(snapshot.next))
                return 0
            if args.command == "start":
                try:
                    initial = WorkflowState(workflow_id=workflow_config["configurable"]["thread_id"], objective=args.objective)
                except Exception as error:
                    print(f"Invalid workflow input ({type(error).__name__}).")
                    return 1
                result = graph.invoke(initial.model_dump(mode="json"), workflow_config, durability="sync")
                _print_invocation(result, initial.workflow_id)
                return 0
            snapshot = graph.get_state(workflow_config)
            if not snapshot.values:
                print("Workflow not found.")
                return 1
            current = WorkflowState.model_validate(snapshot.values)
            if current.approval_status != "pending":
                print(f"Workflow is not waiting for approval (status: {current.approval_status}).")
                return 1
            decision = bool(args.approve)
            action = current.pending_action
            print("Proposed action requires explicit approval:")
            print(f"  {action.tool}: {action.description}")
            print(f"  Arguments: {action.arguments}")
            answer = {"approved": decision, "reason": "Approved by CLI user." if decision else "Rejected by CLI user."}
            result = graph.invoke(Command(resume=answer), workflow_config, durability="sync")
            _print_invocation(result, current.workflow_id)
            return 0
        finally:
            if client is not None:
                client.close()


if __name__ == "__main__":
    raise SystemExit(main())
