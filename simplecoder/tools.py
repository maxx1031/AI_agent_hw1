"""Tool definitions and registry for the SimpleCoder agent.

This module provides the core tools required for the coding agent:
- list_directory: List files and directories
- read_file: Read file contents
- search_files: Search for patterns in files (grep-like)
- write_file: Write/create files
- edit_file: Edit specific parts of files (find and replace)
- execute_python: Execute Python code
"""

import os
import re
import subprocess
import tempfile
import fnmatch
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple


@dataclass
class Tool:
    """Represents a tool that the agent can use."""
    name: str
    description: str
    parameters: Dict[str, Any]
    function: Callable[..., str]
    permission_type: str  # "read", "write", or "execute"

    def to_openai_schema(self) -> dict:
        """Convert tool to OpenAI function calling format."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters
            }
        }

    def execute(self, **kwargs) -> str:
        """Execute the tool with given arguments."""
        return self.function(**kwargs)


class ToolRegistry:
    """Registry for managing available tools."""

    def __init__(self):
        self._tools: Dict[str, Tool] = {}
        self._register_default_tools()

    def _register_default_tools(self) -> None:
        """Register the default set of tools."""
        # 1. List directory tool
        self.register(Tool(
            name="list_directory",
            description="List all files and directories in the specified path. Use this to explore the codebase structure.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "The path to the directory to list (default: current directory)"
                    },
                    "recursive": {
                        "type": "boolean",
                        "description": "Whether to list recursively (default: false)"
                    },
                    "pattern": {
                        "type": "string",
                        "description": "Optional glob pattern to filter files (e.g., '*.py')"
                    }
                },
                "required": []
            },
            function=self._list_directory,
            permission_type="read"
        ))

        # 2. Read file tool
        self.register(Tool(
            name="read_file",
            description="Read the contents of a file at the specified path. Returns the file contents with line numbers.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "The path to the file to read"
                    },
                    "start_line": {
                        "type": "integer",
                        "description": "Optional starting line number (1-indexed)"
                    },
                    "end_line": {
                        "type": "integer",
                        "description": "Optional ending line number (1-indexed, inclusive)"
                    }
                },
                "required": ["path"]
            },
            function=self._read_file,
            permission_type="read"
        ))

        # 3. Search files tool (NEW)
        self.register(Tool(
            name="search_files",
            description="Search for a pattern in files. Supports regex patterns. Returns matching lines with file paths and line numbers.",
            parameters={
                "type": "object",
                "properties": {
                    "pattern": {
                        "type": "string",
                        "description": "The regex pattern to search for"
                    },
                    "path": {
                        "type": "string",
                        "description": "The directory or file to search in (default: current directory)"
                    },
                    "file_pattern": {
                        "type": "string",
                        "description": "Glob pattern for files to search (e.g., '*.py', default: '*')"
                    },
                    "case_sensitive": {
                        "type": "boolean",
                        "description": "Whether search is case-sensitive (default: true)"
                    },
                    "max_results": {
                        "type": "integer",
                        "description": "Maximum number of results to return (default: 50)"
                    }
                },
                "required": ["pattern"]
            },
            function=self._search_files,
            permission_type="read"
        ))

        # 4. Write file tool
        self.register(Tool(
            name="write_file",
            description="Write content to a file at the specified path. Creates the file and parent directories if they don't exist. WARNING: This will overwrite existing files!",
            parameters={
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "The path to the file to write"
                    },
                    "content": {
                        "type": "string",
                        "description": "The content to write to the file"
                    }
                },
                "required": ["path", "content"]
            },
            function=self._write_file,
            permission_type="write"
        ))

        # 5. Edit file tool (NEW)
        self.register(Tool(
            name="edit_file",
            description="Edit a file by replacing specific text. Use this for making targeted changes to existing files without rewriting the entire file.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "The path to the file to edit"
                    },
                    "old_text": {
                        "type": "string",
                        "description": "The exact text to find and replace (must match exactly)"
                    },
                    "new_text": {
                        "type": "string",
                        "description": "The text to replace it with"
                    },
                    "occurrence": {
                        "type": "integer",
                        "description": "Which occurrence to replace (1 = first, -1 = all, default: 1)"
                    }
                },
                "required": ["path", "old_text", "new_text"]
            },
            function=self._edit_file,
            permission_type="write"
        ))

        # 6. Execute Python tool
        self.register(Tool(
            name="execute_python",
            description="Execute Python code and return the output. Use this to run Python scripts or code snippets. Has a 30-second timeout.",
            parameters={
                "type": "object",
                "properties": {
                    "code": {
                        "type": "string",
                        "description": "The Python code to execute"
                    }
                },
                "required": ["code"]
            },
            function=self._execute_python,
            permission_type="execute"
        ))

    def register(self, tool: Tool) -> None:
        """Register a new tool."""
        self._tools[tool.name] = tool

    def get(self, name: str) -> Optional[Tool]:
        """Get a tool by name."""
        return self._tools.get(name)

    def get_all(self) -> List[Tool]:
        """Get all registered tools."""
        return list(self._tools.values())

    def get_openai_schemas(self) -> List[dict]:
        """Get OpenAI function schemas for all tools."""
        return [tool.to_openai_schema() for tool in self._tools.values()]

    # ==================== Tool Implementations ====================

    @staticmethod
    def _list_directory(
        path: str = ".",
        recursive: bool = False,
        pattern: Optional[str] = None
    ) -> str:
        """List directory contents."""
        try:
            path = os.path.expanduser(path)
            if not os.path.exists(path):
                return f"Error: Path '{path}' does not exist."
            if not os.path.isdir(path):
                return f"Error: '{path}' is not a directory."

            entries = []

            if recursive:
                for root, dirs, files in os.walk(path):
                    # Filter hidden directories
                    dirs[:] = [d for d in dirs if not d.startswith('.')]

                    for name in sorted(dirs):
                        rel_path = os.path.relpath(os.path.join(root, name), path)
                        if pattern is None or fnmatch.fnmatch(name, pattern):
                            entries.append(f"  [DIR]  {rel_path}/")

                    for name in sorted(files):
                        if pattern is None or fnmatch.fnmatch(name, pattern):
                            rel_path = os.path.relpath(os.path.join(root, name), path)
                            entries.append(f"  [FILE] {rel_path}")
            else:
                for entry in sorted(os.listdir(path)):
                    if entry.startswith('.'):
                        continue
                    if pattern and not fnmatch.fnmatch(entry, pattern):
                        continue

                    full_path = os.path.join(path, entry)
                    if os.path.isdir(full_path):
                        entries.append(f"  [DIR]  {entry}/")
                    else:
                        entries.append(f"  [FILE] {entry}")

            if not entries:
                return f"Directory '{path}' is empty or no files match the pattern."

            result = [f"Contents of '{path}':"]
            result.extend(entries[:100])  # Limit to 100 entries
            if len(entries) > 100:
                result.append(f"  ... and {len(entries) - 100} more entries")

            return "\n".join(result)

        except PermissionError:
            return f"Error: Permission denied to access '{path}'."
        except Exception as e:
            return f"Error listing directory: {str(e)}"

    @staticmethod
    def _read_file(
        path: str,
        start_line: Optional[int] = None,
        end_line: Optional[int] = None
    ) -> str:
        """Read file contents with optional line range."""
        try:
            path = os.path.expanduser(path)
            with open(path, 'r', encoding='utf-8', errors='replace') as f:
                lines = f.readlines()

            if not lines:
                return f"File '{path}' is empty."

            # Apply line range if specified
            if start_line is not None or end_line is not None:
                start_idx = (start_line - 1) if start_line else 0
                end_idx = end_line if end_line else len(lines)
                start_idx = max(0, start_idx)
                end_idx = min(len(lines), end_idx)
                lines = lines[start_idx:end_idx]
                line_offset = start_idx
            else:
                line_offset = 0

            # Format with line numbers
            numbered_lines = []
            for i, line in enumerate(lines, start=line_offset + 1):
                numbered_lines.append(f"{i:4d} | {line.rstrip()}")

            # Truncate if too long
            if len(numbered_lines) > 500:
                numbered_lines = numbered_lines[:500]
                numbered_lines.append(f"... (truncated, showing first 500 of {len(lines)} lines)")

            header = f"File: {path} ({len(lines)} lines)"
            if start_line or end_line:
                header += f" [showing lines {line_offset + 1}-{line_offset + len(numbered_lines)}]"

            return header + "\n" + "\n".join(numbered_lines)

        except FileNotFoundError:
            return f"Error: File '{path}' not found."
        except PermissionError:
            return f"Error: Permission denied to read '{path}'."
        except Exception as e:
            return f"Error reading file: {str(e)}"

    @staticmethod
    def _search_files(
        pattern: str,
        path: str = ".",
        file_pattern: str = "*",
        case_sensitive: bool = True,
        max_results: int = 50
    ) -> str:
        """Search for pattern in files."""
        try:
            path = os.path.expanduser(path)

            if not os.path.exists(path):
                return f"Error: Path '{path}' does not exist."

            # Compile regex
            flags = 0 if case_sensitive else re.IGNORECASE
            try:
                regex = re.compile(pattern, flags)
            except re.error as e:
                return f"Error: Invalid regex pattern: {e}"

            results = []
            files_searched = 0

            # Get files to search
            if os.path.isfile(path):
                files_to_search = [path]
            else:
                files_to_search = []
                for root, dirs, files in os.walk(path):
                    # Skip hidden directories
                    dirs[:] = [d for d in dirs if not d.startswith('.')]

                    for filename in files:
                        if fnmatch.fnmatch(filename, file_pattern):
                            files_to_search.append(os.path.join(root, filename))

            # Search each file
            for file_path in files_to_search:
                if len(results) >= max_results:
                    break

                try:
                    with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                        for line_num, line in enumerate(f, 1):
                            if regex.search(line):
                                rel_path = os.path.relpath(file_path, path) if os.path.isdir(path) else file_path
                                results.append(f"{rel_path}:{line_num}: {line.rstrip()}")
                                if len(results) >= max_results:
                                    break
                    files_searched += 1
                except (PermissionError, UnicodeDecodeError, IOError):
                    continue

            if not results:
                return f"No matches found for pattern '{pattern}' in {files_searched} files."

            header = f"Search results for '{pattern}' ({len(results)} matches in {files_searched} files):\n"
            if len(results) >= max_results:
                header += f"(limited to first {max_results} results)\n"

            return header + "\n".join(results)

        except Exception as e:
            return f"Error searching files: {str(e)}"

    @staticmethod
    def _write_file(path: str, content: str) -> str:
        """Write content to file."""
        try:
            path = os.path.expanduser(path)
            dir_path = os.path.dirname(path)
            if dir_path:
                os.makedirs(dir_path, exist_ok=True)

            with open(path, 'w', encoding='utf-8') as f:
                f.write(content)

            lines = content.count('\n') + 1
            return f"Successfully wrote {len(content)} bytes ({lines} lines) to '{path}'."

        except PermissionError:
            return f"Error: Permission denied to write to '{path}'."
        except Exception as e:
            return f"Error writing file: {str(e)}"

    @staticmethod
    def _edit_file(
        path: str,
        old_text: str,
        new_text: str,
        occurrence: int = 1
    ) -> str:
        """Edit file by replacing text."""
        try:
            path = os.path.expanduser(path)

            # Read the file
            with open(path, 'r', encoding='utf-8') as f:
                content = f.read()

            # Check if old_text exists
            if old_text not in content:
                # Try to find similar text for helpful error message
                lines = content.splitlines()
                similar_lines = []
                for i, line in enumerate(lines, 1):
                    if any(word in line for word in old_text.split()[:3] if len(word) > 2):
                        similar_lines.append(f"  Line {i}: {line.strip()[:80]}")
                        if len(similar_lines) >= 3:
                            break

                error_msg = f"Error: Could not find the specified text in '{path}'."
                if similar_lines:
                    error_msg += "\n\nDid you mean one of these lines?\n" + "\n".join(similar_lines)
                return error_msg

            # Count occurrences
            count = content.count(old_text)

            # Perform replacement
            if occurrence == -1:
                # Replace all occurrences
                new_content = content.replace(old_text, new_text)
                replaced = count
            elif occurrence == 1:
                # Replace first occurrence
                new_content = content.replace(old_text, new_text, 1)
                replaced = 1
            else:
                # Replace specific occurrence
                if occurrence > count:
                    return f"Error: Only {count} occurrences found, cannot replace occurrence #{occurrence}."

                # Find and replace the nth occurrence
                idx = -1
                for i in range(occurrence):
                    idx = content.find(old_text, idx + 1)

                new_content = content[:idx] + new_text + content[idx + len(old_text):]
                replaced = 1

            # Write the file
            with open(path, 'w', encoding='utf-8') as f:
                f.write(new_content)

            # Generate diff-like output
            old_lines = old_text.splitlines()
            new_lines = new_text.splitlines()

            diff_preview = []
            for line in old_lines[:3]:
                diff_preview.append(f"- {line}")
            if len(old_lines) > 3:
                diff_preview.append(f"  ... ({len(old_lines) - 3} more lines removed)")
            for line in new_lines[:3]:
                diff_preview.append(f"+ {line}")
            if len(new_lines) > 3:
                diff_preview.append(f"  ... ({len(new_lines) - 3} more lines added)")

            return f"Successfully edited '{path}' ({replaced} replacement(s) made).\n\nChanges:\n" + "\n".join(diff_preview)

        except FileNotFoundError:
            return f"Error: File '{path}' not found."
        except PermissionError:
            return f"Error: Permission denied to edit '{path}'."
        except Exception as e:
            return f"Error editing file: {str(e)}"

    @staticmethod
    def _execute_python(code: str) -> str:
        """Execute Python code in a subprocess."""
        try:
            with tempfile.NamedTemporaryFile(
                mode='w',
                suffix='.py',
                delete=False,
                encoding='utf-8'
            ) as f:
                f.write(code)
                temp_file = f.name

            try:
                result = subprocess.run(
                    ['python3', temp_file],
                    capture_output=True,
                    text=True,
                    timeout=30,
                    cwd=os.getcwd()
                )

                output_parts = []
                if result.stdout:
                    output_parts.append(f"Output:\n{result.stdout}")
                if result.stderr:
                    output_parts.append(f"Errors:\n{result.stderr}")
                if result.returncode != 0:
                    output_parts.append(f"Exit code: {result.returncode}")

                if not output_parts:
                    return "Code executed successfully with no output."
                return "\n".join(output_parts)
            finally:
                os.unlink(temp_file)

        except subprocess.TimeoutExpired:
            return "Error: Code execution timed out (30 second limit)."
        except FileNotFoundError:
            # Try 'python' if 'python3' not found
            try:
                result = subprocess.run(
                    ['python', temp_file],
                    capture_output=True,
                    text=True,
                    timeout=30
                )
                output_parts = []
                if result.stdout:
                    output_parts.append(f"Output:\n{result.stdout}")
                if result.stderr:
                    output_parts.append(f"Errors:\n{result.stderr}")
                return "\n".join(output_parts) if output_parts else "Code executed successfully."
            except Exception as e:
                return f"Error: Python interpreter not found: {str(e)}"
        except Exception as e:
            return f"Error executing code: {str(e)}"
