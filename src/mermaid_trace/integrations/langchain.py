"""
LangChain Integration Module for MermaidTrace.

This module provides a LangChain Callback Handler that allows you to automatically
generate Mermaid sequence diagrams for your LangChain chains, LLM calls, and tool usage.
"""

from typing import Any, Dict, List, Optional, Sequence, TYPE_CHECKING
import uuid

from ..core.events import FlowEvent
from ..core.context import LogContext
from ..core.decorators import get_flow_logger

if TYPE_CHECKING:
    from langchain_core.callbacks import BaseCallbackHandler
    from langchain_core.outputs import LLMResult
    from langchain_core.agents import AgentAction, AgentFinish
    from langchain_core.documents import Document
else:
    try:
        from langchain_core.callbacks import BaseCallbackHandler
        from langchain_core.outputs import LLMResult
        from langchain_core.agents import AgentAction, AgentFinish
        from langchain_core.documents import Document
    except ImportError:
        BaseCallbackHandler = object
        LLMResult = Any
        AgentAction = Any
        AgentFinish = Any
        Document = Any


class MermaidTraceCallbackHandler(BaseCallbackHandler):
    """LangChain Callback Handler that records execution flow as Mermaid sequence diagrams.

    This handler intercepts LangChain events (Chain, LLM, Tool, Agent) and logs them as
    FlowEvents, which are then processed by MermaidTrace to generate diagrams.
    """

    def __init__(self, host_name: str = "LangChain"):
        """Initialize the callback handler.

        Args:
            host_name: The name of the host participant in the diagram.
                Defaults to "LangChain".
        """
        if BaseCallbackHandler is object:
            raise ImportError(
                "langchain-core is required to use MermaidTraceCallbackHandler. "
                "Install it with `pip install langchain-core`."
            )
        self.host_name = host_name
        self.logger = get_flow_logger()
        # Per-run_id participant stacks to prevent concurrent chain executions
        # from corrupting each other's participant attribution.
        self._participant_stacks: Dict[Any, List[str]] = {}

    def _get_stack(self, run_id: Any) -> List[str]:
        """Get the participant stack for a specific run_id."""
        key = run_id if run_id is not None else "__default__"
        if key not in self._participant_stacks:
            self._participant_stacks[key] = []
        return self._participant_stacks[key]

    def _push(self, run_id: Any, name: str) -> None:
        """Push a participant onto the stack for the given run_id."""
        self._get_stack(run_id).append(name)

    def _pop(self, run_id: Any) -> Optional[str]:
        """Pop a participant from the stack for the given run_id."""
        stack = self._get_stack(run_id)
        if stack:
            return stack.pop()
        return None

    def _stack_empty(self, run_id: Any) -> bool:
        """Check if the stack for the given run_id is empty."""
        return len(self._get_stack(run_id)) == 0

    def _get_current_source(self, run_id: Any = None) -> str:
        """Get the current source participant from stack or context."""
        stack = self._get_stack(run_id)
        if stack:
            return stack[-1]
        return str(LogContext.get("current_participant", self.host_name))

    def on_chain_start(
        self,
        serialized: Optional[Dict[str, Any]],
        inputs: Dict[str, Any],
        *,
        run_id: Any = None,
        parent_run_id: Any = None,
        tags: Optional[List[str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        """Run when chain starts running."""
        target = (
            (serialized.get("name") if serialized else None)
            or kwargs.get("name")
            or "Chain"
        )
        source = self._get_current_source(parent_run_id)

        event = FlowEvent(
            source=source,
            target=target,
            action="Run Chain",
            message=f"Start Chain: {target}",
            trace_id=LogContext.get("trace_id", str(uuid.uuid4())),
            params=str(inputs),
        )
        self.logger.info(
            f"{source} -> {target}: {event.action}", extra={"flow_event": event}
        )
        self._push(run_id, target)

    def on_chain_end(
        self,
        outputs: Dict[str, Any],
        *,
        run_id: Any = None,
        parent_run_id: Any = None,
        **kwargs: Any,
    ) -> None:
        """Run when chain ends running."""
        if self._stack_empty(run_id):
            return

        target = self._pop(run_id)
        if target is None:
            return
        source = self._get_current_source(parent_run_id)

        event = FlowEvent(
            source=target,
            target=source,
            action="Finish Chain",
            message="Chain Complete",
            trace_id=LogContext.get("trace_id", str(uuid.uuid4())),
            result=str(outputs),
            is_return=True,
        )
        self.logger.info(
            f"{target} -> {source}: {event.action}", extra={"flow_event": event}
        )

    def on_llm_start(
        self,
        serialized: Optional[Dict[str, Any]],
        prompts: List[str],
        *,
        run_id: Any = None,
        parent_run_id: Any = None,
        tags: Optional[List[str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        """Run when LLM starts running."""
        target = (serialized.get("name") if serialized else None) or "LLM"
        source = self._get_current_source(parent_run_id)

        event = FlowEvent(
            source=source,
            target=target,
            action="Prompt",
            message="LLM Request",
            trace_id=LogContext.get("trace_id", str(uuid.uuid4())),
            params=str(prompts),
        )
        self.logger.info(
            f"{source} -> {target}: {event.action}", extra={"flow_event": event}
        )
        self._push(run_id, target)

    def on_chat_model_start(
        self,
        serialized: Optional[Dict[str, Any]],
        messages: List[List[Any]],
        *,
        run_id: Any = None,
        parent_run_id: Any = None,
        tags: Optional[List[str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        """Run when Chat Model starts running."""
        target = (serialized.get("name") if serialized else None) or "ChatModel"
        source = self._get_current_source(parent_run_id)

        event = FlowEvent(
            source=source,
            target=target,
            action="Chat",
            message="ChatModel Request",
            trace_id=LogContext.get("trace_id", str(uuid.uuid4())),
            params=str(messages),
        )
        self.logger.info(
            f"{source} -> {target}: {event.action}", extra={"flow_event": event}
        )
        self._push(run_id, target)

    def on_llm_end(
        self,
        response: LLMResult,
        *,
        run_id: Any = None,
        parent_run_id: Any = None,
        **kwargs: Any,
    ) -> None:
        """Run when LLM ends running."""
        if self._stack_empty(run_id):
            return

        source = self._pop(run_id)
        if source is None:
            return
        target = self._get_current_source(parent_run_id)

        event = FlowEvent(
            source=source,
            target=target,
            action="Response",
            message="LLM/Chat Completion",
            trace_id=LogContext.get("trace_id", str(uuid.uuid4())),
            result=str(response.generations),
            is_return=True,
        )
        self.logger.info(
            f"{source} -> {target}: {event.action}", extra={"flow_event": event}
        )

    def on_llm_error(
        self,
        error: BaseException,
        *,
        run_id: Any = None,
        parent_run_id: Any = None,
        **kwargs: Any,
    ) -> None:
        """Run when LLM errors."""
        if self._stack_empty(run_id):
            return
        target = self._pop(run_id)
        if target is None:
            return
        source = self._get_current_source(parent_run_id)
        event = FlowEvent(
            source=target,
            target=source,
            action="Error",
            message=f"LLM Error: {type(error).__name__}",
            trace_id=LogContext.get("trace_id", str(uuid.uuid4())),
            is_error=True,
            error_message=str(error),
            is_return=True,
        )
        self.logger.info(
            f"{target} -> {source}: {event.action}", extra={"flow_event": event}
        )

    def on_retriever_start(
        self,
        serialized: Optional[Dict[str, Any]],
        query: str,
        *,
        run_id: Any = None,
        parent_run_id: Any = None,
        tags: Optional[List[str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        """Run when Retriever starts running."""
        target = (serialized.get("name") if serialized else None) or "Retriever"
        source = self._get_current_source(parent_run_id)

        event = FlowEvent(
            source=source,
            target=target,
            action="Retrieve",
            message=f"Query: {query[:50]}...",
            trace_id=LogContext.get("trace_id", str(uuid.uuid4())),
            params=query,
        )
        self.logger.info(
            f"{source} -> {target}: {event.action}", extra={"flow_event": event}
        )
        self._push(run_id, target)

    def on_retriever_end(
        self,
        documents: Sequence[Document],
        *,
        run_id: Any = None,
        parent_run_id: Any = None,
        **kwargs: Any,
    ) -> Any:
        """Run when Retriever ends running."""
        if self._stack_empty(run_id):
            return

        target = self._pop(run_id)
        if target is None:
            return
        source = self._get_current_source(parent_run_id)

        event = FlowEvent(
            source=target,
            target=source,
            action="Documents",
            message=f"Retrieved {len(documents)} docs",
            trace_id=LogContext.get("trace_id", str(uuid.uuid4())),
            result=f"Count: {len(documents)}",
            is_return=True,
        )
        self.logger.info(
            f"{target} -> {source}: {event.action}", extra={"flow_event": event}
        )

    def on_tool_start(
        self,
        serialized: Optional[Dict[str, Any]],
        input_str: str,
        *,
        run_id: Any = None,
        parent_run_id: Any = None,
        tags: Optional[List[str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        """Run when tool starts running."""
        target = (serialized.get("name") if serialized else None) or "Tool"
        source = self._get_current_source(parent_run_id)

        event = FlowEvent(
            source=source,
            target=target,
            action="Call Tool",
            message=f"Tool: {target}",
            trace_id=LogContext.get("trace_id", str(uuid.uuid4())),
            params=input_str,
        )
        self.logger.info(
            f"{source} -> {target}: {event.action}", extra={"flow_event": event}
        )
        self._push(run_id, target)

    def on_tool_end(
        self,
        output: Any,
        *,
        run_id: Any = None,
        parent_run_id: Any = None,
        **kwargs: Any,
    ) -> None:
        """Run when tool ends running."""
        if self._stack_empty(run_id):
            return

        target = self._pop(run_id)
        if target is None:
            return
        source = self._get_current_source(parent_run_id)

        event = FlowEvent(
            source=target,
            target=source,
            action="Finish Tool",
            message="Tool Complete",
            trace_id=LogContext.get("trace_id", str(uuid.uuid4())),
            result=str(output),
            is_return=True,
        )
        self.logger.info(
            f"{target} -> {source}: {event.action}", extra={"flow_event": event}
        )

    def on_agent_action(
        self,
        action: AgentAction,
        *,
        run_id: Any = None,
        parent_run_id: Any = None,
        **kwargs: Any,
    ) -> Any:
        """Run on agent action."""
        target = action.tool
        source = self._get_current_source(run_id)

        event = FlowEvent(
            source=source,
            target=target,
            action="Agent Action",
            message=f"Decided to use: {target}",
            trace_id=LogContext.get("trace_id", str(uuid.uuid4())),
            params=str(action.tool_input),
        )
        self.logger.info(
            f"{source} -> {target}: {event.action}", extra={"flow_event": event}
        )

    def on_agent_finish(
        self,
        finish: AgentFinish,
        *,
        run_id: Any = None,
        parent_run_id: Any = None,
        **kwargs: Any,
    ) -> Any:
        """Run on agent finish."""
        source = self._get_current_source(run_id)
        target = "User"  # Usually agents finish by returning to the user

        event = FlowEvent(
            source=source,
            target=target,
            action="Agent Finish",
            message="Final Answer Ready",
            trace_id=LogContext.get("trace_id", str(uuid.uuid4())),
            result=str(finish.return_values),
            is_return=True,
        )
        self.logger.info(
            f"{source} -> {target}: {event.action}", extra={"flow_event": event}
        )

    def on_chain_error(
        self,
        error: BaseException,
        *,
        run_id: Any = None,
        parent_run_id: Any = None,
        **kwargs: Any,
    ) -> None:
        """Run when chain errors."""
        if self._stack_empty(run_id):
            return
        target = self._pop(run_id)
        if target is None:
            return
        source = self._get_current_source(parent_run_id)
        event = FlowEvent(
            source=target,
            target=source,
            action="Error",
            message=f"Chain Error: {type(error).__name__}",
            trace_id=LogContext.get("trace_id", str(uuid.uuid4())),
            is_error=True,
            error_message=str(error),
            is_return=True,
        )
        self.logger.info(
            f"{target} -> {source}: {event.action}", extra={"flow_event": event}
        )

    def on_tool_error(
        self,
        error: BaseException,
        *,
        run_id: Any = None,
        parent_run_id: Any = None,
        **kwargs: Any,
    ) -> None:
        """Run when tool errors."""
        if self._stack_empty(run_id):
            return
        target = self._pop(run_id)
        if target is None:
            return
        source = self._get_current_source(parent_run_id)
        event = FlowEvent(
            source=target,
            target=source,
            action="Error",
            message=f"Tool Error: {type(error).__name__}",
            trace_id=LogContext.get("trace_id", str(uuid.uuid4())),
            is_error=True,
            error_message=str(error),
            is_return=True,
        )
        self.logger.info(
            f"{target} -> {source}: {event.action}", extra={"flow_event": event}
        )
