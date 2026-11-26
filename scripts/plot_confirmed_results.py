#!/usr/bin/env python3
"""Render measured same-node paired results from the committed evidence reports.

This documentation tool uses matplotlib; it is not an inference dependency.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=ROOT/'docs/figures')
    args=parser.parse_args()
    args.output_dir.mkdir(parents=True,exist_ok=True)
    font=FontProperties(fname='/usr/share/fonts/google-noto-cjk/NotoSansCJK-Regular.ttc')
    reports=[('attention-paired-full-generation-20261126.json','仅注意力优化','恢复版 VAE'),
             ('fused-paired-full-generation-20261126.json','注意力 + 调制融合','恢复版 VAE'),
             ('complete-paired-full-generation-20261127.json','完整九齿组合','九齿 VAE · 原版头 RMS')]
    final='final-paired-full-generation-20261127.json'
    if (ROOT/'benchmarks'/final).is_file():
        reports.append((final,'完整组合 + 窄头 RMS','九齿 VAE · 九齿窄头 RMS'))
    figure,axes=plt.subplots(1,len(reports),figsize=(4.6*len(reports),4.9),sharey=True)
    colors=['#64748b','#087f8c']
    for axis,(filename,title,scope) in zip(axes,reports):
        report=json.loads((ROOT/'benchmarks'/filename).read_text())
        assert report['completed'] and report['same_node_and_resources']
        medians=report['median_request_seconds']
        candidate=next(key for key in medians if key!='restored')
        values=[medians['restored'],medians[candidate]]
        axis.bar([0,1],values,width=.58,color=colors,zorder=2)
        for x,key in enumerate(('restored',candidate)):
            samples=[r['request_seconds'] for r in report['samples'] if r['attention_policy']==key]
            axis.scatter([x-.09,x+.09][:len(samples)],samples,color='#172033',s=20,zorder=3)
            axis.text(x,values[x]+19,f'{values[x]:.1f} s',ha='center',fontsize=12,color='#172033')
        axis.set_title(title,fontproperties=font,fontsize=15,pad=15)
        axis.set_xticks([0,1],['恢复版','候选'],fontproperties=font,fontsize=12)
        axis.set_ylim(0,760)
        axis.grid(axis='y',alpha=.2,zorder=0)
        axis.set_axisbelow(True)
        axis.spines[['top','right']].set_visible(False)
        axis.text(.5,.94,f"耗时减少 {report['request_time_reduction_percent']:.2f}%",
                  transform=axis.transAxes,ha='center',fontproperties=font,fontsize=13,color=colors[1])
        axis.text(.5,-.20,f"{scope}\n独立配对实验 · 作业 {report['job']}",transform=axis.transAxes,
                  ha='center',fontproperties=font,fontsize=10,color='#475569')
    axes[0].set_ylabel('完整请求时间 / 秒',fontproperties=font,fontsize=12)
    figure.text(.5,.98,'八卡完整生成：预热后 A/B/A/B 请求中位数',ha='center',va='top',fontproperties=font,fontsize=16)
    figure.text(.5,.025,'1344×768 · 124 帧 · 49 次主干预测；各图为独立实测，不叠乘速度比。黑点为实际测量。',
                 ha='center',fontproperties=font,fontsize=10,color='#475569')
    figure.tight_layout(rect=(0,.10,1,.92))
    for suffix in ('png','svg','pdf'):
        destination=args.output_dir/f'confirmed-paired-performance.{suffix}'
        figure.savefig(destination,dpi=180,bbox_inches='tight')
        if suffix=='svg':
            destination.write_text('\n'.join(line.rstrip() for line in destination.read_text().splitlines())+'\n')


if __name__=='__main__':main()
