#!/usr/bin/env python3
"""Compare isolated NT resize against the unchanged Torchvision CPU path."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(Path(__file__).resolve().parent))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    report=dict(passed=False,checks=[],registered_in_inference=False,full_generation_verified=False,
                performance_claim=False,source_sha256=hashlib.sha256(
                    (ROOT/'songshan_h3/vision_resize_math.py').read_bytes()).hexdigest())
    args.output.parent.mkdir(parents=True,exist_ok=True)
    try:
        import torch
        from torchvision.transforms.v2.functional import resize,InterpolationMode
        from vision_resize_math import resize_uint8
        from PIL import Image
        import numpy as np
        torch.set_num_threads(4)
        torch.manual_seed(593)
        public=torch.from_numpy(np.array(Image.open(ROOT/'samples/minimax_h3_public/first_frame.png').convert('RGB'))).permute(2,0,1).unsqueeze(0)
        random=torch.randint(0,256,(2,3,37,59),dtype=torch.uint8)
        cases=[(random,(32,64)),(random,(73,117)),(random,(7,11)),
               (random,(37,59)),(random,(37,13)),(random,(11,59)),
               (random[...,::2,::2],(13,47)),(public,(1088,1920)),(public,(768,1344))]
        for input,size in cases:
            expected=resize(input,list(size),interpolation=InterpolationMode.BICUBIC,antialias=True)
            device=input.to('cuda')
            started=time.perf_counter()
            actual=resize_uint8(device,size).cpu()
            record=dict(input_shape=list(input.shape),target=list(size),
                        bit_exact=torch.equal(actual,expected),
                        max_abs_error=int((actual.to(torch.int32)-expected.to(torch.int32)).abs().max()),
                        differing_pixels=int((actual!=expected).sum()),
                        including_jit_seconds=time.perf_counter()-started)
            report['checks'].append(record)
            print(json.dumps(record),flush=True)
            args.output.write_text(json.dumps(report,indent=2)+'\n')
            assert record['bit_exact'],record
        report['passed']=True
        return 0
    except Exception:
        report['error']=traceback.format_exc()
        print(report['error'],flush=True)
        return 1
    finally:
        args.output.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    raise SystemExit(main())
