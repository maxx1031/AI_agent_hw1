"""Main Agent class with ReAct loop for the SimpleCoder agent."""

import glob as glob_module
import json
import os
from typing import Any, Dict, List, Optional
import litellm
from rich.console import Console
from rich.panel import Panel
from rich.rule import Rule
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn
from rich.text import Text

from simplecoder.tools import ToolRegistry
from simplecoder.permissions import PermissionManager, PermissionRequest
from simplecoder.context import ContextManager, ContextCompactor
from simplecoder.rag import Embedder, CodeIndexer, RAGRetriever
from simplecoder.planner import TaskPlanner


SYSTEM_PROMPT = """You are SimpleCoder, an AI coding assistant. You help users with programming tasks by reading, writing, searching, and executing code.

You have access to the following tools:
- list_directory: List files and directories in a path (supports recursive listing and glob patterns)
- read_file: Read file contents (supports line ranges)
- search_files: Search for patterns in files using regex (grep-like functionality)
- write_file: Create or overwrite a file with new content
- edit_file: Edit a file by replacing specific text (for targeted modifications)
- execute_python: Execute Python code and return output

When helping users:
1. Think step by step about what needs to be done
2. First explore the codebase using list_directory and search_files
3. Read relevant files before making changes
4. Use edit_file for small changes, write_file for new files or complete rewrites
5. Provide clear explanations of what you're doing
6. Handle errors gracefully and explain issues

Best practices:
- Always read a file before editing it
- Use search_files to find code patterns across the codebase
- Prefer edit_file over write_file when making targeted changes
- Test your changes by reading the file after editing

Always be helpful, accurate, and efficient in your responses."""

# Tool display configuration: icon, color
TOOL_DISPLAY = {
    "read_file":      ("📄", "blue"),
    "write_file":     ("✏️ ", "green"),
    "edit_file":      ("🔧", "yellow"),
    "list_directory": ("📁", "cyan"),
    "search_files":   ("🔍", "magenta"),
    "execute_python": ("▶ ", "red"),
}


class Agent:
    """ReAct-style coding agent with tool calling capabilities."""

    def __init__(
        self,
        model: str = "gpt-4o",
        max_iterations: int = 10,
        verbose: bool = False,
        use_planning: bool = False,
        use_rag: bool = False,
        rag_embedder: str = "text-embedding-3-small",
        rag_index_pattern: str = "**/*.py",
        auto_approve: bool = False
    ):
        self._model = model
        self._max_iterations = max_iterations
        self._verbose = verbose
        self._use_planning = use_planning
        self._use_rag = use_rag
        self._rag_embedder = rag_embedder
        self._rag_index_pattern = rag_index_pattern

        # Initialize components
        self._console = Console()
        self._tools = ToolRegistry()
        self._permissions = PermissionManager(auto_approve=auto_approve)
        self._context = ContextManager()
        self._compactor = ContextCompactor(model=model)
        self._planner = TaskPlanner(model=model)

        # RAG components (initialized lazily)
        self._rag_retriever: Optional[RAGRetriever] = None

    def _init_rag(self) -> None:
        """Initialize RAG components if not already done."""
        if self._rag_retriever is not None:
            return

        embedder = Embedder(model=self._rag_embedder)
        indexer = CodeIndexer(embedder)
        self._rag_retriever = RAGRetriever(embedder, indexer)

        # Count files first for the progress bar
        cwd = os.getcwd()
        pattern = os.path.join(cwd, self._rag_index_pattern)
        files = glob_module.glob(pattern, recursive=True)
        file_count = len(files)

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TaskProgressColumn(),
            console=self._console,
            transient=True,
        ) as progress:
            task_id = progress.add_task(
                f"[cyan]Indexing {file_count} file(s)...[/cyan]",
                total=file_count
            )
            count = self._rag_retriever.index(cwd, self._rag_index_pattern)
            progress.update(task_id, completed=file_count)

        self._console.print(
            f"[dim]✓ Indexed [bold]{count}[/bold] code chunks from [bold]{file_count}[/bold] file(s)[/dim]"
        )

    def run(self, task: str) -> str:
        """Run the agent on a task and return the final response."""
        # Reset context for new task
        self._context.clear()
        self._context.set_system_message(SYSTEM_PROMPT)

        # Planning phase
        plan_context = ""
        if self._use_planning:
            if self._verbose:
                self._console.print("[dim]Planning task decomposition...[/dim]")

            tasks = self._planner.plan(task)
            plan_context = self._planner.format_plan(tasks)

            if self._verbose:
                self._console.print(Panel(plan_context, title="Task Plan", border_style="blue"))

        # RAG phase
        rag_context = ""
        if self._use_rag:
            self._init_rag()
            if self._rag_retriever:
                chunks = self._rag_retriever.retrieve(task, top_k=5)
                rag_context = self._rag_retriever.format_context(chunks)

                if self._verbose and chunks:
                    self._console.print(f"[dim]Retrieved {len(chunks)} relevant code chunks[/dim]")

        # Build initial user message with context
        user_message = task
        if plan_context:
            user_message = f"{plan_context}\n\nUser Request: {task}"
        if rag_context:
            user_message = f"{rag_context}\n\n{user_message}"

        self._context.add_user_message(user_message)

        # ReAct loop
        for iteration in range(self._max_iterations):
            if self._verbose:
                self._console.print(
                    Rule(
                        f"[dim]Iteration {iteration + 1}/{self._max_iterations}[/dim]",
                        style="dim"
                    )
                )

            # Call LLM (with spinner)
            response = self._call_llm()

            if response is None:
                return "Error: Failed to get response from LLM."

            # Check for tool calls
            tool_calls = response.get("tool_calls")

            if tool_calls:
                # Add assistant message with tool calls
                self._context.add_assistant_message(
                    content=response.get("content"),
                    tool_calls=tool_calls
                )

                # Execute each tool call
                for tool_call in tool_calls:
                    self._execute_tool_call(tool_call)
            else:
                # No tool calls - return final response
                content = response.get("content", "")
                if content:
                    return content
                return "Task completed."

            # Check if context needs compaction
            if self._context.needs_compaction():
                if self._verbose:
                    self._console.print("[dim]Compacting context...[/dim]")
                self._compactor.compact(self._context)

        return "Reached maximum iterations. Task may be incomplete."

    def _call_llm(self) -> Optional[Dict[str, Any]]:
        """Call the LLM with a spinner, returning parsed response."""
        with self._console.status(
            "[bold green]Thinking...[/bold green]",
            spinner="dots"
        ):
            return self._call_llm_raw()

    def _call_llm_raw(self) -> Optional[Dict[str, Any]]:
        """Call the LLM with current context and tools."""
        try:
            response = litellm.completion(
                model=self._model,
                messages=self._context.get_messages(),
                tools=self._tools.get_openai_schemas(),
                tool_choice="auto"
            )

            message = response.choices[0].message

            # Extract tool calls if present
            tool_calls = None
            if hasattr(message, 'tool_calls') and message.tool_calls:
                tool_calls = []
                for tc in message.tool_calls:
                    tool_calls.append({
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments
                        }
                    })

            return {
                "content": message.content,
                "tool_calls": tool_calls
            }

        except Exception as e:
            if self._verbose:
                self._console.print(f"[red]LLM Error: {str(e)}[/red]")
            return None

    def _execute_tool_call(self, tool_call: dict) -> None:
        """Execute a single tool call and add result to context."""
        tool_id = tool_call["id"]
        function = tool_call["function"]
        tool_name = function["name"]
        arguments_str = function["arguments"]

        # Parse arguments
        try:
            arguments = json.loads(arguments_str)
        except json.JSONDecodeError:
            result = f"Error: Invalid arguments JSON: {arguments_str}"
            self._context.add_tool_result(tool_id, tool_name, result)
            return

        # Get tool
        tool = self._tools.get(tool_name)
        if not tool:
            result = f"Error: Unknown tool '{tool_name}'"
            self._context.add_tool_result(tool_id, tool_name, result)
            return

        # Check permission
        permission_request = PermissionRequest(
            tool_name=tool_name,
            permission_type=tool.permission_type,
            details=self._format_tool_details(tool_name, arguments)
        )

        if not self._permissions.check_permission(permission_request):
            result = f"Permission denied for {tool_name}"
            self._context.add_tool_result(tool_id, tool_name, result)
            return

        # Tool display config
        icon, color = TOOL_DISPLAY.get(tool_name, ("⚙️ ", "white"))
        summary = self._format_tool_summary(tool_name, arguments)

        # Print tool call header
        header = Text()
        header.append(f"{icon} ", style=color)
        header.append(tool_name, style=f"bold {color}")
        header.append(f"  {summary}", style="dim")
        self._console.print(header)

        # Execute tool
        try:
            result = tool.execute(**arguments)
        except Exception as e:
            result = f"Error executing {tool_name}: {str(e)}"

        # Show result panel in verbose mode
        if self._verbose:
            display_result = result[:500] + "..." if len(result) > 500 else result
            self._console.print(
                Panel(
                    display_result,
                    title=f"[dim]{tool_name} result[/dim]",
                    border_style="dim",
                    padding=(0, 1)
                )
            )

        self._context.add_tool_result(tool_id, tool_name, result)

    def _format_tool_summary(self, tool_name: str, arguments: dict) -> str:
        """Format a short one-line summary of the tool call arguments."""
        if tool_name == "read_file":
            path = arguments.get('path', 'unknown')
            start = arguments.get('start_line')
            end = arguments.get('end_line')
            if start or end:
                return f"{path} (lines {start or 1}-{end or 'end'})"
            return path
        elif tool_name == "write_file":
            path = arguments.get('path', 'unknown')
            content_len = len(arguments.get('content', ''))
            return f"{path}  [{content_len} bytes]"
        elif tool_name == "edit_file":
            path = arguments.get('path', 'unknown')
            old_text = arguments.get('old_text', '')
            preview = old_text[:40] + "..." if len(old_text) > 40 else old_text
            return f"{path}  \"{preview.strip()}\""
        elif tool_name == "list_directory":
            path = arguments.get('path', '.')
            recursive = arguments.get('recursive', False)
            return path + (" (recursive)" if recursive else "")
        elif tool_name == "search_files":
            pattern = arguments.get('pattern', '')
            path = arguments.get('path', '.')
            return f"'{pattern}' in {path}"
        elif tool_name == "execute_python":
            code = arguments.get('code', '')
            first_line = code.splitlines()[0] if code.strip() else ''
            preview = first_line[:60] + "..." if len(first_line) > 60 else first_line
            return preview
        else:
            return str(arguments)[:80]

    def _format_tool_details(self, tool_name: str, arguments: dict) -> str:
        """Format tool call details for permission request."""
        if tool_name == "read_file":
            path = arguments.get('path', 'unknown')
            start = arguments.get('start_line')
            end = arguments.get('end_line')
            if start or end:
                return f"Read file: {path} (lines {start or 1}-{end or 'end'})"
            return f"Read file: {path}"
        elif tool_name == "write_file":
            path = arguments.get('path', 'unknown')
            content_len = len(arguments.get('content', ''))
            return f"Write {content_len} bytes to: {path}"
        elif tool_name == "edit_file":
            path = arguments.get('path', 'unknown')
            old_text = arguments.get('old_text', '')
            preview = old_text[:50] + "..." if len(old_text) > 50 else old_text
            return f"Edit file: {path}\nReplace: {preview}"
        elif tool_name == "list_directory":
            path = arguments.get('path', '.')
            recursive = arguments.get('recursive', False)
            return f"List directory: {path}" + (" (recursive)" if recursive else "")
        elif tool_name == "search_files":
            pattern = arguments.get('pattern', '')
            path = arguments.get('path', '.')
            return f"Search for '{pattern}' in: {path}"
        elif tool_name == "execute_python":
            code = arguments.get('code', '')
            preview = code[:100] + "..." if len(code) > 100 else code
            return f"Execute Python code:\n{preview}"
        else:
            return f"Execute {tool_name} with arguments: {arguments}"
