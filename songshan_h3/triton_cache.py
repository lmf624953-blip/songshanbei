"""Atomic Triton artifact writes without deleting shared cache directories.

The vendor FileCacheManager removes a per-write directory and its empty
parents after publishing each file. NFS cleanup can raise EBUSY even after
the artifact has been committed, interrupting one native TP worker. A
same-directory temporary file needs no directory cleanup and preserves the
upstream file/group formats and cache keys.
"""
import os
import tempfile

from triton.runtime.cache import FileCacheManager


class SharedFilesystemCacheManager(FileCacheManager):
    def put(self,data,filename,binary=True):
        if not self.cache_dir:
            raise RuntimeError('Could not create or locate cache dir')
        binary=isinstance(data,bytes)
        if not binary:
            data=str(data)
        assert self.lock_path is not None
        destination=self._make_path(filename)
        descriptor,temporary=tempfile.mkstemp(prefix='.h3-put-',dir=self.cache_dir)
        try:
            with os.fdopen(descriptor,'wb' if binary else 'w') as stream:
                stream.write(data)
            os.replace(temporary,destination)
        finally:
            # After replace there is no temporary path. A failed write/replace
            # must propagate; cleanup must not replace the original exception.
            try:
                os.unlink(temporary)
            except OSError:
                pass
        return destination
