"""Chat template formatting for LSD-Detector training data.

Formats conversation data into Qwen2.5 chat template format,
matching the format expected at inference time.
"""

from __future__ import annotations

from jinja2 import BaseLoader, Environment

# Qwen2.5 chat template
_CHAT_TEMPLATE = (
    "{% for message in messages %}"
    "{{'<|im_start|>' + '<|' + message['role'] + '|>' + message['content'] + '<|im_end|>'}}"
    "{% endfor %}"
)

_env = Environment(loader=BaseLoader())
_template = _env.from_string(_CHAT_TEMPLATE)


def format_messages(messages: list[dict[str, str]]) -> str:
    """Format a conversation into Qwen chat template string.

    Args:
        messages: List of {"role": "user"|"assistant", "content": "..."} dicts.

    Returns:
        Formatted string with special tokens.
    """
    return _template.render(messages=messages)


def create_eou_positive(messages: list[dict[str, str]]) -> str:
    """Create a positive EOU example (complete conversation ending at a turn boundary)."""
    return format_messages(messages)


def create_eou_negative(messages: list[dict[str, str]], truncate_ratio: float = 0.5) -> str:
    """Create a negative EOU example by truncating the last message.

    Args:
        messages: Full conversation messages.
        truncate_ratio: How much of the last message to keep (0.0-1.0).

    Returns:
        Formatted string with truncated last message.
    """
    if not messages:
        return ""

    truncated = [m.copy() for m in messages]
    last_content = truncated[-1]["content"]
    words = last_content.split()
    keep_count = max(1, int(len(words) * truncate_ratio))
    truncated[-1]["content"] = " ".join(words[:keep_count])

    return format_messages(truncated)
