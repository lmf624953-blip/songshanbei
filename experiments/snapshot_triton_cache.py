"""Record backend cache contents/timestamps, without storing any tensor data."""
import hashlib
import json
from pathlib import Path
import sys

root=Path(sys.argv[1])
records={str(path.relative_to(root)):dict(bytes=path.stat().st_size,mtime_ns=path.stat().st_mtime_ns,
    sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    for path in sorted(root.rglob('*')) if path.is_file()}
Path(sys.argv[2]).write_text(json.dumps(dict(root=str(root),files=records),indent=2)+'\n')
print(f'Backend cache snapshot: {len(records)} files',flush=True)
