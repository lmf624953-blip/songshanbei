#!/usr/bin/env python3
"""Check atomic shared-cache publication, concurrent readers and error propagation."""
from concurrent.futures import ThreadPoolExecutor
import errno
import json
import os
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from triton import knobs
from triton.runtime.cache import FileCacheManager,get_cache_manager
from songshan_h3.triton_cache import SharedFilesystemCacheManager


def main():
    root=ROOT/'artifacts/cache-atomic-validation'
    root.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as directory:
        with knobs.cache.scope():
            knobs.cache.dir=directory
            manager=SharedFilesystemCacheManager('atomic')
            expected=[bytes([i])*65536 for i in range(8)]
            manager.put(expected[0],'shared.bin')
            def writer(index):
                for iteration in range(16):
                    manager.put(expected[index],'shared.bin')
                    value=Path(manager.get_file('shared.bin')).read_bytes()
                    assert value in expected,'Reader observed a partial artifact'
                return True
            with ThreadPoolExecutor(max_workers=8) as pool:
                assert all(pool.map(writer,range(8)))
            source=manager.put('text artifact','unit.ttir',binary=False)
            manager.put_group('kernel.json',{'unit.ttir':source})
            assert manager.get_group('kernel.json')=={'unit.ttir':source}
            # Upstream readers must understand the exact same on-disk format.
            assert FileCacheManager('atomic').get_group('kernel.json')=={'unit.ttir':source}
            with patch('os.removedirs',side_effect=OSError(errno.EBUSY,'injected cleanup failure')):
                assert Path(manager.put(b'valid','cleanup.bin')).read_bytes()==b'valid'
                try:FileCacheManager('control').put(b'valid','cleanup.bin')
                except OSError as error:assert error.errno==errno.EBUSY
                else:raise AssertionError('Control did not reproduce cleanup error')
            with patch('os.replace',side_effect=OSError(errno.ENOSPC,'injected publication failure')):
                try:manager.put(b'invalid','shared.bin')
                except OSError as error:assert error.errno==errno.ENOSPC
                else:raise AssertionError('A real publication error was hidden')
            assert Path(manager.get_file('shared.bin')).read_bytes() in expected
            assert not list(Path(manager.cache_dir).glob('.h3-put-*'))
            os.environ['TRITON_CACHE_MANAGER']='songshan_h3.triton_cache:SharedFilesystemCacheManager'
            assert isinstance(get_cache_manager('ab'*32),SharedFilesystemCacheManager)
    report=dict(passed=True,concurrent_writes=128,partial_artifacts_observed=0,
        upstream_group_format_compatible=True,cleanup_failure_control_reproduced=True,
        publication_errors_propagated=True,no_device_execution=True)
    (ROOT/'artifacts/triton-cache-check.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
