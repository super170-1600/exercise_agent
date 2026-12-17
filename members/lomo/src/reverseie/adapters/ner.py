from .common import MappedTaskAdapter

class NERTaskAdapter(MappedTaskAdapter):
    task_name = "ner"
    default_instruction = "Identify the named entities in the text."
