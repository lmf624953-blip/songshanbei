#!/usr/bin/env python3
"""结合旧完整资格与新目录实际复测进行最终选版；未完成记录不得提升资格。"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(value, message):
    if not value:
        raise ValueError(message)


def review(release, experiment, run, code):
    require((run / 'benchmark.json').is_file(), '统一resident尚无完整benchmark.json，不得选版')
    require((run / 'exit-code').read_text().strip() == '0', '统一resident未成功退出')
    require(Path(str(run / 'sequence') + '.exit-code').read_text().strip() == '0', '实际生成进程未成功退出')
    benchmark = read(run / 'benchmark.json')
    require(benchmark['protocol'] == 'minimax-h3-public-a-vae-process-paired-v1'
            and benchmark['completed_sequence'] == ['A'] * 8
            and benchmark['summarized_request_indices'] == list(range(8)), '实际测量协议不符')
    require(benchmark['wall']['mean_time_reduction_percent'] >= 3
            and min(benchmark['wall']['paired_reduction_percent']['samples']) > 0, '完整请求未达到可靠3%门槛')
    source = code / 'optimization/dcu-kernel-autotune/candidates/vae-process-scheduling'
    sys.path.insert(0,str(source))
    from release_identity import check
    identity = check(release, code)
    record = read(release / 'release.json')
    manifest = read(run / 'sequence/source/manifest.json')
    require(all(manifest['builds'][name]['path'] == path for name,path in record['components'].items()),
            '复测未实际加载新发布组件')
    require(manifest['runtime']['native_sha256'] == record['identity']['native_sha256'], '实际native不符')
    for name, expected in record['runtime_source_sha256'].items():
        require(manifest['sources'][name] == expected and digest(run / 'sequence/source' / name) == expected,
                '关键执行源码与资格不同：' + name)
    require('optimization/dcu-kernel-autotune/candidates/vae-process-scheduling/profile.py' not in manifest['sources'],
            '仍存在遮蔽标准库的旧诊断文件')
    imports, ipc = read(run / 'import-preflight.json'), read(run / 'ipc-preflight.json')
    require(imports['complete'] and not imports['stdlib_collisions']
            and not imports['imports']['cuda_initialized'] and not imports['imports']['model_weights_loaded'],
            '独立worker导入预检未通过')
    require(ipc['complete'] and ipc['worker_exit_codes'] == [0,0] and len(ipc['checks']) == 6,
            '实际worker入口IPC预检未通过')
    resident = read(experiment / 'qualification/benchmark.json')
    require(resident['resident_qualification_passed'] and resident['all_11_media_byte_equal']
            and len(resident['records']) == 11, '原完整多用例资格不完整')
    for row in resident['records']:
        path = experiment / 'qualification/steady-paired' / f'{row["index"]:02d}-{row["case"]}' / 'video.mp4'
        require(digest(path) == row['output_sha256'] and row['transformer_calls'] == 49,
                '原成片或完整计算证据变化')
    official = read(experiment / 'official-summary.json')
    require(official['official_default_passed'] and official['media_byte_equal_to_accepted']
            and digest(experiment / 'official/video.mp4') == official['media_sha256'], '普通默认入口资格不完整')
    numeric = read(experiment / 'verification/result.json')
    require(all(numeric[name] for name in ('complete','numerical_checks_passed','source_unchanged','steady_allocated_exactly_stable'))
            and len(numeric['records']) == 52 and len(numeric['stability']) == 32
            and numeric['worker_exit_codes'] == [0] * 7, '独立数值与稳态资格不完整')
    trace = read(experiment / 'trace-recovered-v2/summary.json')
    pmc = read(experiment / 'pmc-summary/summary.json')
    require(trace['complete'] and trace['kernel_events'] == 671811 and trace['attention_events'] == 15120,
            '恢复时间线资格不完整')
    require(digest(experiment / 'trace-all/hipprof.db') == trace['database_sha256'], '原始trace数据库变化')
    require(pmc['complete'] and pmc['total_records'] == 15120
            and digest(experiment / 'pmc-all/pmc.txt') == pmc['raw_files']['pmc.txt']['sha256'], '独立原生PMC不符')
    first = code / 'runtime/unified-dog-input/first_frame.png'
    require(digest(first) == 'b97c3487ca35da0c803fba3787cf2b7f936d3d4595548ae5b7b576c19934be54', '官方首帧不符')
    for name in ('minimax_h3.py','minimax_h3_compare.py'):
        relative='h3/frameworks/InfiniLM/examples/'+name
        original=subprocess.check_output(['git','show','45b2c3094d8d189e030f8984d7c07dead4db690a:'+relative],cwd=code)
        require((code/relative).read_bytes() == original
                and (code/'runtime/h3-runtime/sources/InfiniLM/examples'/name).read_bytes() == original,
                '官方入口或评测脚本被修改')
    deployed_adapters={}
    for path in sorted((code/'runtime/songshan_h3').rglob('*.py')):
        relative='h3/songshan_h3/'+str(path.relative_to(code/'runtime/songshan_h3'))
        qualified_source=subprocess.check_output(['git','show','ecf1d5f51ac2a3a18b78a2f1a49d66ef537bd56c:'+relative],cwd=code)
        require(path.read_bytes()==qualified_source and (code/relative).read_bytes()==qualified_source,
                '部署适配器与已验收源码不同：'+relative)
        deployed_adapters[relative]=digest(path)
    require(len(deployed_adapters)==8,'部署适配器文件覆盖不完整')
    vae_relative='h3/frameworks/diffusers/src/diffusers/models/autoencoders/autoencoder_kl_minimax_h3.py'
    vae_path=code/'runtime/.venv/lib/python3.11/site-packages/diffusers/models/autoencoders/autoencoder_kl_minimax_h3.py'
    original_vae=subprocess.check_output(['git','show','45b2c3094d8d189e030f8984d7c07dead4db690a:'+vae_relative],cwd=code)
    require(vae_path.read_bytes()==original_vae and (code/vae_relative).read_bytes()==original_vae,
            '实际部署VAE源码与固定基线不同')
    media=[]
    for row in benchmark['records']:
        path=run/'sequence'/f'{row["index"]:02d}-A'/'video.mp4'
        require(digest(path) == record['expected_media_sha256']['A'] and row['transformer_calls'] == 49,
                '新目录成片或调用次数不符')
        media.append(dict(index=row['index'],sha256=digest(path)))
    return dict(ready=True,scope='新发布目录八次完整A；原普通入口、11请求B/C及独立诊断按同一执行源码和二进制身份复用',
        reviewed_at=datetime.now(timezone.utc).isoformat(),node=socket.gethostname(),
        release=str(release),review_source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=code,text=True).strip(),
        actual_source_snapshot_sha256=digest(run/'sequence/source/manifest.json'),actual_runtime=manifest['runtime'],
        identity=identity['identity'],binary_artifacts_checked=identity['binary_artifacts_checked'],
        runtime_sources_checked=identity['runtime_sources_checked'],
        release_state_before_review=dict(qualified=identity['qualified'],selected=identity['selected']),
        deployed_adapter_sha256=deployed_adapters,deployed_vae_sha256=digest(vae_path),
        wall=benchmark['wall'],stages=benchmark['stages'],new_media=media,
        official_spec=dict(width=768,height=928,steps=50,frames=124,seed=42,transformer_calls=49),
        evidence=dict(new_resident=dict(path=str(run/'benchmark.json'),sha256=digest(run/'benchmark.json')),
            previous_resident=dict(path=str(experiment/'qualification/benchmark.json'),sha256=digest(experiment/'qualification/benchmark.json')),
            official=dict(path=str(experiment/'official-summary.json'),sha256=digest(experiment/'official-summary.json')),
            numeric=dict(path=str(experiment/'verification/result.json'),sha256=digest(experiment/'verification/result.json')),
            trace=dict(path=str(experiment/'trace-recovered-v2/summary.json'),sha256=digest(experiment/'trace-recovered-v2/summary.json')),
            pmc=dict(path=str(experiment/'pmc-summary/summary.json'),sha256=digest(experiment/'pmc-summary/summary.json'))),
        compiler_cache_optimization=False,all_weights_rehashed=False,
        limits=['完整显存数据含CPU进程与整卡采样，五秒采样可能漏瞬时峰值','第三方基础计算能力许可需如实申报并由出题方认定',
                '有限用例和有限搜索，不代表隐藏用例最高分或全局最优'])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('release',type=Path)
    parser.add_argument('experiment',type=Path)
    parser.add_argument('run',type=Path)
    parser.add_argument('--code',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--selected-config',type=Path)
    parser.add_argument('--promote',action='store_true')
    args=parser.parse_args()
    require(not args.output.exists(),'审阅输出必须为新文件')
    release,experiment,run,code=(path.resolve(strict=True) for path in (args.release,args.experiment,args.run,args.code))
    result=review(release,experiment,run,code)
    result['reviewer_sha256']=digest(Path(__file__).resolve())
    if args.promote:
        require(args.selected_config is not None,'提升默认需要显式配置路径')
        selected=args.selected_config.resolve(strict=True)
        previous=selected.read_text()
        record=read(release/'release.json')
        expected='source '+str(Path(record['reference_release'])/'candidate.env')
        require([line for line in previous.splitlines() if line.strip() and not line.startswith('#')] == [expected],
                '当前默认已被其他操作修改，保持原文件并退出')
        result['previous_selected_config']=previous
        result['selected_config']=str(selected)
        result['selected']=True
        (release/'selection.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
        shutil.copy2(run/'benchmark.json',release/'qualification/published-resident.json')
        record['qualified']=True;record['selected']=True
        record['qualification_gates'].update(packaged_runtime=True,unified_measurement_entry=True)
        record['selection']=str(release/'selection.json');record['selection_sha256']=digest(release/'selection.json')
        (release/'release.json').write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n')
        text='# 七进程VAE：完整默认入口、多用例、原始数值、资源稳态、独立trace/PMC及发布目录统一复测通过。\n'
        text+='source '+str(release/'candidate.env')+'\n'
        temporary=selected.with_name(selected.name+'.new-vae-selection')
        with temporary.open('x') as stream:stream.write(text)
        os.replace(temporary,selected)
    args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(dict(ready=True,promoted=args.promote,wall=result['wall']),ensure_ascii=False))


if __name__=='__main__':main()
