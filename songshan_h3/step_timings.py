"""Time complete modular output steps, including streamed decode/transfer."""
from functools import wraps


class StepTimings:
    def __init__(self,timings,steps):
        self._saved=[]
        try:
            for owner,label in steps:
                original=owner.__call__
                def wrap(callback,name):
                    @wraps(callback)
                    def measured(*args,**kwargs):
                        with timings.measure(name,synchronize=True):
                            return callback(*args,**kwargs)
                    return measured
                self._saved.append((owner,original))
                owner.__call__=wrap(original,label)
        except Exception:
            self.close()
            raise

    def close(self):
        for owner,original in reversed(self._saved):
            owner.__call__=original
        self._saved.clear()
