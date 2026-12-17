class QualityFilter:
    def rejection(self, source_id, stage, reasons, **evidence):
        return {"source_id":source_id,"stage":stage,"reject_reason":list(dict.fromkeys(reasons)),**evidence}
