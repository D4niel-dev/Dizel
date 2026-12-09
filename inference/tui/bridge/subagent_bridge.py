"""Messages a parent turn posts when it delegates to a child run."""

from textual.message import Message


class SubagentBridge:
    class Started(Message):
        def __init__(self, child_id: str, title: str, goal: str):
            self.child_id = child_id
            self.title = title
            self.goal = goal
            super().__init__()

    class Updated(Message):
        def __init__(
            self,
            child_id: str,
            status: str = "running",
            detail: str = "",
            tool_count: int = 0,
        ):
            self.child_id = child_id
            self.status = status
            self.detail = detail
            self.tool_count = tool_count
            super().__init__()

    class Finished(Message):
        def __init__(
            self,
            child_id: str,
            status: str,
            *,
            result: str = "",
            error: str = "",
            detail: str = "",
            tool_count: int = 0,
            elapsed_ms: float = 0,
        ):
            self.child_id = child_id
            self.status = status
            self.result = result
            self.error = error
            self.detail = detail
            self.tool_count = tool_count
            self.elapsed_ms = elapsed_ms
            super().__init__()
