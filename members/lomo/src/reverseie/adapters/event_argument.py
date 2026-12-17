from .common import MappedTaskAdapter

class EventArgumentTaskAdapter(MappedTaskAdapter):
    task_name = "event_argument"
    default_instruction = "Extract the event arguments expressed in the text."
