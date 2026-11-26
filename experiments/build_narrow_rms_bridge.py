#!/usr/bin/env python3
"""Compile the isolated host-only experiment against an existing Core install."""
import os
from pathlib import Path
import subprocess
import sysconfig
import pybind11
import torch

HERE=Path(__file__).resolve().parent
project=Path(os.environ['H3_PROJECT_ROOT']).resolve()
core=Path(os.environ['INFINI_ROOT'])
torch_root=Path(torch.__file__).resolve().parent
output=HERE/('_narrow_rms_bridge'+sysconfig.get_config_var('EXT_SUFFIX'))
command=[os.environ.get('CXX','c++'),'-std=c++17','-O2','-shared','-fPIC','-DENABLE_ATEN',
    f'-D_GLIBCXX_USE_CXX11_ABI={int(torch._C._GLIBCXX_USE_CXX11_ABI)}',
    '-I'+pybind11.get_include(),'-I'+sysconfig.get_paths()['include'],
    '-I'+str(project/'.local/include'),'-I'+str(torch_root/'include'),
    '-I'+str(torch_root/'include/torch/csrc/api/include'),'-I'+str(core/'include'),
    str(HERE/'narrow_rms_bridge.cc'),'-L'+str(core/'lib'),'-linfinicore_cpp_api',
    '-L'+str(torch_root/'lib'),'-ltorch_python','-ltorch','-ltorch_cpu','-lc10',
    '-Wl,-rpath,'+str(core/'lib'),'-Wl,-rpath,'+str(torch_root/'lib'),'-o',str(output)]
subprocess.run(command,check=True)
print(output)
