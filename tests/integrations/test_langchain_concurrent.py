"""
Regression tests for LangChain callback handler concurrent isolation.

These tests reproduce the bug where a single MermaidTraceCallbackHandler
instance shared across concurrent LangChain chain executions causes
participant stack corruption — chain A's end event attributes to chain B's
participant.

The fix keys the participant stack by run_id, so concurrent chains
maintain independent stacks.
"""

import pytest
from unittest.mock import MagicMock, patch
from mermaid_trace.integrations.langchain import MermaidTraceCallbackHandler


def test_concurrent_chain_executions():
    """
    Regression test: Simulate 3 concurrent chain executions with different
    run_ids. Each chain should maintain its own participant stack.
    """
    with patch(
        "mermaid_trace.integrations.langchain.BaseCallbackHandler",
        new=type("BaseCallbackHandler", (), {}),
    ):
        handler = MermaidTraceCallbackHandler()
        handler.logger = MagicMock()

        # Simulate interleaved concurrent chain executions:
        # Chain A starts, Chain B starts, Chain A's LLM starts,
        # Chain B's tool starts, Chain A's LLM ends, etc.

        run_id_a = "run_a"
        run_id_b = "run_b"
        run_id_c = "run_c"

        # Chain A starts
        handler.on_chain_start(
            {"name": "ChainA"}, {"input": "a"}, run_id=run_id_a
        )
        stack_a = handler._get_stack(run_id_a)
        assert len(stack_a) == 1
        assert stack_a[-1] == "ChainA"

        # Chain B starts (interleaved)
        handler.on_chain_start(
            {"name": "ChainB"}, {"input": "b"}, run_id=run_id_b
        )
        stack_b = handler._get_stack(run_id_b)
        assert len(stack_b) == 1
        assert stack_b[-1] == "ChainB"

        # Chain A should still be unaffected
        assert len(handler._get_stack(run_id_a)) == 1
        assert handler._get_stack(run_id_a)[-1] == "ChainA"

        # Chain A's LLM starts
        handler.on_llm_start(
            {"name": "GPT4"}, ["prompt_a"], run_id="llm_a", parent_run_id=run_id_a
        )
        stack_llm_a = handler._get_stack("llm_a")
        assert len(stack_llm_a) == 1
        assert stack_llm_a[-1] == "GPT4"

        # Chain B's tool starts
        handler.on_tool_start(
            {"name": "Search"}, "query_b", run_id="tool_b", parent_run_id=run_id_b
        )
        stack_tool_b = handler._get_stack("tool_b")
        assert len(stack_tool_b) == 1
        assert stack_tool_b[-1] == "Search"

        # Chain C starts (even more interleaving)
        handler.on_chain_start(
            {"name": "ChainC"}, {"input": "c"}, run_id=run_id_c
        )

        # Now end things in a different order

        # Chain B's tool ends
        handler.on_tool_end("result_b", run_id="tool_b", parent_run_id=run_id_b)
        assert len(handler._get_stack("tool_b")) == 0

        # Chain A's LLM ends
        mock_res = MagicMock()
        mock_res.generations = [[]]
        handler.on_llm_end(mock_res, run_id="llm_a", parent_run_id=run_id_a)
        assert len(handler._get_stack("llm_a")) == 0

        # Chain A ends
        handler.on_chain_end({"output": "a_result"}, run_id=run_id_a)
        assert len(handler._get_stack(run_id_a)) == 0

        # Chain B should still be active
        assert len(handler._get_stack(run_id_b)) == 1

        # Chain B ends
        handler.on_chain_end({"output": "b_result"}, run_id=run_id_b)
        assert len(handler._get_stack(run_id_b)) == 0

        # Chain C ends
        handler.on_chain_end({"output": "c_result"}, run_id=run_id_c)
        assert len(handler._get_stack(run_id_c)) == 0


def test_chain_error_with_concurrent_chains():
    """
    Regression test: When one chain errors, it should pop from its own
    run_id stack, not corrupt other chains' stacks.
    """
    with patch(
        "mermaid_trace.integrations.langchain.BaseCallbackHandler",
        new=type("BaseCallbackHandler", (), {}),
    ):
        handler = MermaidTraceCallbackHandler()
        handler.logger = MagicMock()

        # Start two chains
        handler.on_chain_start(
            {"name": "ChainA"}, {}, run_id="run_a"
        )
        handler.on_chain_start(
            {"name": "ChainB"}, {}, run_id="run_b"
        )

        # Chain A errors
        handler.on_chain_error(
            ValueError("Chain A failed"), run_id="run_a"
        )

        # Chain A's stack should be empty
        assert len(handler._get_stack("run_a")) == 0

        # Chain B's stack should be unaffected
        assert len(handler._get_stack("run_b")) == 1
        assert handler._get_stack("run_b")[-1] == "ChainB"

        # Chain B should still be able to end normally
        handler.on_chain_end({"output": "ok"}, run_id="run_b")
        assert len(handler._get_stack("run_b")) == 0


def test_llm_error_isolated_by_run_id():
    """
    Regression test: LLM errors should only affect the run_id's stack.
    """
    with patch(
        "mermaid_trace.integrations.langchain.BaseCallbackHandler",
        new=type("BaseCallbackHandler", (), {}),
    ):
        handler = MermaidTraceCallbackHandler()
        handler.logger = MagicMock()

        # Two LLM calls running concurrently
        handler.on_llm_start(
            {"name": "LLM_1"}, ["p1"], run_id="llm_1"
        )
        handler.on_llm_start(
            {"name": "LLM_2"}, ["p2"], run_id="llm_2"
        )

        # LLM_1 errors
        handler.on_llm_error(
            RuntimeError("timeout"), run_id="llm_1"
        )

        assert len(handler._get_stack("llm_1")) == 0
        assert len(handler._get_stack("llm_2")) == 1
        assert handler._get_stack("llm_2")[-1] == "LLM_2"


def test_retriever_isolated_by_run_id():
    """
    Regression test: Retriever start/end should be isolated per run_id.
    """
    with patch(
        "mermaid_trace.integrations.langchain.BaseCallbackHandler",
        new=type("BaseCallbackHandler", (), {}),
    ):
        handler = MermaidTraceCallbackHandler()
        handler.logger = MagicMock()

        # Two retrievers
        handler.on_retriever_start(
            {"name": "RAG_1"}, "query1", run_id="ret_1"
        )
        handler.on_retriever_start(
            {"name": "RAG_2"}, "query2", run_id="ret_2"
        )

        # RAG_1 ends
        handler.on_retriever_end(
            [MagicMock()], run_id="ret_1"
        )

        assert len(handler._get_stack("ret_1")) == 0
        assert len(handler._get_stack("ret_2")) == 1

        # RAG_2 ends
        handler.on_retriever_end(
            [MagicMock(), MagicMock()], run_id="ret_2"
        )
        assert len(handler._get_stack("ret_2")) == 0
