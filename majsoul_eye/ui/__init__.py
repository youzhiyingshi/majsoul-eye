"""实时建议展示层。"""

from .advice import AdvicePresenter, HudState, action_detail, action_headline
from .event_log import EventLogPresenter, LogLine, format_event, format_header

__all__ = [
    "AdvicePresenter", "HudState", "action_detail", "action_headline",
    "EventLogPresenter", "LogLine", "format_event", "format_header",
]
