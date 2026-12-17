from .event import EventTaskAdapter
from .event_argument import EventArgumentTaskAdapter
from .ner import NERTaskAdapter
from .ondemand import OnDemandTaskAdapter
from .relation import RelationTaskAdapter
from .registry import TASK_REGISTRY, get_task, register_task

register_task("ondemand", OnDemandTaskAdapter)
register_task("ner", NERTaskAdapter)
register_task("relation", RelationTaskAdapter)
register_task("event", EventTaskAdapter)
register_task("event_argument", EventArgumentTaskAdapter)

__all__ = ["TASK_REGISTRY", "get_task", "register_task"]
