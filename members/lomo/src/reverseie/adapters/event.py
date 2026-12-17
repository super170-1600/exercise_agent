from .common import MappedTaskAdapter

class EventTaskAdapter(MappedTaskAdapter):
    task_name = "event"
    default_instruction = "Extract the events expressed in the text."
