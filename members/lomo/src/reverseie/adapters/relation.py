from .common import MappedTaskAdapter

class RelationTaskAdapter(MappedTaskAdapter):
    task_name = "relation"
    default_instruction = "Extract the relations expressed in the text."
