#!/usr/bin/env python3
"""在加载模型权重前检查真实worker模块导入与标准库名称遮蔽。"""
import argparse
import json
from pathlib import Path
import subprocess
import sys


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    if args.output.exists():
        parser.error('输出必须是新文件')
    here=Path(__file__).resolve().parent
    collisions=sorted(path.name for path in here.glob('*.py') if path.stem in sys.stdlib_module_names)
    if collisions:
        args.output.write_text(json.dumps(dict(complete=False,stdlib_collisions=collisions),ensure_ascii=False,indent=2)+'\n')
        raise RuntimeError('候选目录遮蔽标准库模块：'+','.join(collisions))
    command=r'''
import cProfile, json, profile
from pathlib import Path
import torch
import bench
import process_runtime
from diffusers.models.autoencoders.autoencoder_kl_minimax_h3 import AutoencoderKLMiniMaxH3
assert Path(profile.__file__).resolve().parent != Path.cwd().resolve()
assert not torch.cuda.is_initialized()
print(json.dumps(dict(profile_module=profile.__file__,worker_imported=callable(bench.worker),
    pool_imported=callable(process_runtime.Workers),vae_class=AutoencoderKLMiniMaxH3.__name__,
    cuda_initialized=False,model_weights_loaded=False)))
'''
    process=subprocess.run([sys.executable,'-c',command],cwd=here,text=True,
                           stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=180)
    result=dict(complete=process.returncode==0,stdlib_collisions=collisions,
                returncode=process.returncode,stdout=process.stdout,stderr=process.stderr)
    if result['complete']:
        result['imports']=json.loads(process.stdout.strip().splitlines()[-1])
    args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    if not result['complete']:
        raise RuntimeError('独立worker导入失败，详见'+str(args.output))
    print(json.dumps(dict(complete=True,**result['imports']),ensure_ascii=False))


if __name__=='__main__':main()
