"""Permission management for the SimpleCoder agent."""

import json
import os
from dataclasses import dataclass, field
from typing import Dict
from enum import Enum
from rich.console import Console
from rich.prompt import Confirm


class PermissionLevel(Enum):
    """Permission levels for tool operations."""
    DENIED = "denied"
    ONCE = "once"
    SESSION = "session"


@dataclass
class PermissionRequest:
    """Represents a permission request for a tool operation."""
    tool_name: str
    permission_type: str  # "read", "write", or "execute"
    details: str  # Human-readable description of the operation


class PermissionManager:
    """Manages permissions for tool operations."""

    PERMISSION_FILE = ".simplecoder_permissions.json"

    def __init__(self, auto_approve: bool = False):
        self._console = Console()
        self._session_permissions: Dict[str, bool] = {}
        self._auto_approve = auto_approve
        self._load_session_permissions()

    def _get_permission_key(self, tool_name: str, permission_type: str) -> str:
        """Generate a unique key for a permission."""
        return f"{permission_type}:{tool_name}"

    def _load_session_permissions(self) -> None:
        """Load session permissions from file if exists."""
        if os.path.exists(self.PERMISSION_FILE):
            try:
                with open(self.PERMISSION_FILE, 'r') as f:
                    self._session_permissions = json.load(f)
            except (json.JSONDecodeError, IOError):
                self._session_permissions = {}

    def _save_session_permissions(self) -> None:
        """Save session permissions to file."""
        try:
            with open(self.PERMISSION_FILE, 'w') as f:
                json.dump(self._session_permissions, f, indent=2)
        except IOError:
            pass  # Silently fail if we can't write

    def check_permission(self, request: PermissionRequest) -> bool:
        """Check if a permission is granted, prompting user if necessary."""
        if self._auto_approve:
            return True

        key = self._get_permission_key(request.tool_name, request.permission_type)

        # Check if we have a session permission
        if key in self._session_permissions:
            return self._session_permissions[key]

        # Prompt user for permission
        return self._prompt_for_permission(request, key)

    def _prompt_for_permission(self, request: PermissionRequest, key: str) -> bool:
        """Prompt the user for permission."""
        self._console.print()
        self._console.print(f"[bold yellow]Permission Required[/bold yellow]")
        self._console.print(f"Tool: [cyan]{request.tool_name}[/cyan]")
        self._console.print(f"Type: [cyan]{request.permission_type}[/cyan]")
        self._console.print(f"Details: {request.details}")
        self._console.print()

        # Ask for one-time permission
        if not Confirm.ask("[bold]Allow this operation?[/bold]", default=True):
            self._console.print("[red]Permission denied.[/red]")
            return False

        # Ask if they want to allow for the session
        if Confirm.ask("Allow all [cyan]{0}[/cyan] operations for this session?".format(
            request.permission_type
        ), default=False):
            self._session_permissions[key] = True
            self._save_session_permissions()
            self._console.print(f"[green]Permission granted for session.[/green]")

        return True

    def grant_session_permission(self, tool_name: str, permission_type: str) -> None:
        """Programmatically grant a session permission."""
        key = self._get_permission_key(tool_name, permission_type)
        self._session_permissions[key] = True
        self._save_session_permissions()

    def revoke_session_permission(self, tool_name: str, permission_type: str) -> None:
        """Revoke a session permission."""
        key = self._get_permission_key(tool_name, permission_type)
        if key in self._session_permissions:
            del self._session_permissions[key]
            self._save_session_permissions()

    def clear_all_permissions(self) -> None:
        """Clear all session permissions."""
        self._session_permissions = {}
        if os.path.exists(self.PERMISSION_FILE):
            os.remove(self.PERMISSION_FILE)

    def list_permissions(self) -> Dict[str, bool]:
        """List all current session permissions."""
        return self._session_permissions.copy()
