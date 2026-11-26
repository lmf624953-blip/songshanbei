"""Opt-in host diagnostics before native workers discard Python error filenames.

No retry, cache mutation or numerical change. Enable only for investigation by
putting this directory on PYTHONPATH and setting H3_CACHE_DIAGNOSTICS.
"""
import os

if os.environ.get('H3_CACHE_DIAGNOSTICS'):
    import functools
    import json
    from pathlib import Path
    import threading
    import time
    import sys
    from triton.compiler.compiler import CompiledKernel

    _original=CompiledKernel.__init__

    @functools.wraps(_original)
    def _diagnose(self,src,metadata_group,hash):
        try:
            return _original(self,src,metadata_group,hash)
        except OSError as error:
            records=[]
            cursor=error.__traceback__
            while cursor is not None:
                frame=cursor.tb_frame
                manager=frame.f_locals.get('fn_cache_manager')
                record=dict(file=frame.f_code.co_filename,function=frame.f_code.co_name,line=cursor.tb_lineno)
                if manager is not None:
                    record.update(cache_manager=type(manager).__module__+'.'+type(manager).__qualname__,
                                  cache_dir=getattr(manager,'cache_dir',None))
                records.append(record)
                cursor=cursor.tb_next
            caller=sys._getframe().f_back
            while caller is not None:
                manager=caller.f_locals.get('fn_cache_manager')
                if manager is not None:
                    records.append(dict(file=caller.f_code.co_filename,function=caller.f_code.co_name,
                        cache_manager=type(manager).__module__+'.'+type(manager).__qualname__,
                        cache_dir=getattr(manager,'cache_dir',None)))
                caller=caller.f_back
            files={}
            for name,value in metadata_group.items():
                path=Path(value)
                try:
                    details=dict(exists=path.exists(),parent_exists=path.parent.exists(),
                        directory_files=[p.name for p in path.parent.iterdir()][:40])
                except OSError as detail_error:
                    details=dict(stat_error=repr(detail_error))
                files[str(name)]=dict(path=str(path),**details)
            report=dict(error=repr(error),filename=error.filename,kernel_hash=hash,
                kernel_name=getattr(src,'name',None),metadata_group=files,frames=records,
                process=os.getpid(),thread=threading.get_ident(),
                configured_manager=os.environ.get('TRITON_CACHE_MANAGER'),
                configured_cache=os.environ.get('TRITON_CACHE_DIR'))
            try:
                directory=Path(os.environ['H3_CACHE_DIAGNOSTICS'])
                directory.mkdir(parents=True,exist_ok=True)
                path=directory/f'cache-error-{os.getpid()}-{threading.get_ident()}-{time.time_ns()}.json'
                path.write_text(json.dumps(report,indent=2)+'\n')
                print('CompiledKernel cache diagnostic:',path,flush=True)
            except OSError as diagnostic_error:
                print('Unable to write cache diagnostic:',repr(diagnostic_error),flush=True)
            raise

    CompiledKernel.__init__=_diagnose
