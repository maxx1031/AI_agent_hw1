"""Context management and compression for the SimpleCoder agent."""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
import litellm


@dataclass
class Message:
    """Represents a message in the conversation."""
    role: str  # "system", "user", "assistant", or "tool"
    content: Optional[str] = None
    tool_calls: Optional[List[dict]] = None
    tool_call_id: Optional[str] = None
    name: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert message to dictionary format for API calls."""
        msg = {"role": self.role}
        if self.content is not None:
            msg["content"] = self.content
        if self.tool_calls is not None:
            msg["tool_calls"] = self.tool_calls
        if self.tool_call_id is not None:
            msg["tool_call_id"] = self.tool_call_id
        if self.name is not None:
            msg["name"] = self.name
        return msg


class ContextManager:
    """Manages the conversation context/history."""

    def __init__(self, max_messages: int = 50):
        self._messages: List[Message] = []
        self._system_message: Optional[Message] = None
        self._max_messages = max_messages

    def set_system_message(self, content: str) -> None:
        """Set the system message."""
        self._system_message = Message(role="system", content=content)

    def add_user_message(self, content: str) -> None:
        """Add a user message to the context."""
        self._messages.append(Message(role="user", content=content))

    def add_assistant_message(
        self,
        content: Optional[str] = None,
        tool_calls: Optional[List[dict]] = None
    ) -> None:
        """Add an assistant message to the context."""
        self._messages.append(Message(
            role="assistant",
            content=content,
            tool_calls=tool_calls
        ))

    def add_tool_result(self, tool_call_id: str, name: str, result: str) -> None:
        """Add a tool result to the context."""
        self._messages.append(Message(
            role="tool",
            content=result,
            tool_call_id=tool_call_id,
            name=name
        ))

    def get_messages(self) -> List[Dict[str, Any]]:
        """Get all messages in API format."""
        messages = []
        if self._system_message:
            messages.append(self._system_message.to_dict())
        messages.extend(msg.to_dict() for msg in self._messages)
        return messages

    def get_message_count(self) -> int:
        """Get the number of messages (excluding system message)."""
        return len(self._messages)

    def needs_compaction(self, threshold: Optional[int] = None) -> bool:
        """Check if context needs compaction."""
        threshold = threshold or self._max_messages
        return len(self._messages) > threshold

    def clear(self) -> None:
        """Clear all messages except system message."""
        self._messages = []

    def get_recent_messages(self, count: int) -> List[Message]:
        """Get the most recent messages."""
        return self._messages[-count:] if count < len(self._messages) else self._messages[:]

    def replace_messages(self, summary: str, recent_count: int = 5) -> None:
        """Replace old messages with a summary, keeping recent messages."""
        recent = self.get_recent_messages(recent_count)
        self._messages = [
            Message(role="user", content=f"[Previous conversation summary]: {summary}")
        ] + recent


class ContextCompactor:
    """Compresses conversation context by summarizing old messages."""

    def __init__(self, model: str = "gpt-4o"):
        self._model = model

    def compact(self, context_manager: ContextManager, keep_recent: int = 5) -> None:
        """Compact the context by summarizing older messages."""
        if not context_manager.needs_compaction():
            return

        messages = context_manager.get_messages()
        # Skip system message and keep recent
        messages_to_summarize = messages[1:-keep_recent] if len(messages) > keep_recent + 1 else []

        if not messages_to_summarize:
            return

        summary = self._generate_summary(messages_to_summarize)
        context_manager.replace_messages(summary, keep_recent)

    def _generate_summary(self, messages: List[dict]) -> str:
        """Generate a summary of the given messages using LLM."""
        # Format messages for summarization
        formatted = []
        for msg in messages:
            role = msg.get("role", "unknown")
            content = msg.get("content", "")
            if content:
                formatted.append(f"{role}: {content}")

        conversation_text = "\n".join(formatted)

        summary_prompt = f"""Summarize the following conversation between a user and an AI coding assistant.
Focus on:
1. What tasks were requested
2. What actions were taken (files read, written, code executed)
3. Key outcomes or results
4. Any important context for continuing the conversation

Conversation:
{conversation_text}

Provide a concise summary (2-4 sentences):"""

        try:
            response = litellm.completion(
                model=self._model,
                messages=[{"role": "user", "content": summary_prompt}],
                max_tokens=300
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            # Fallback to a simple truncation if summarization fails
            return f"[Summary generation failed: {str(e)}. Previous conversation had {len(messages)} messages about coding tasks.]"
