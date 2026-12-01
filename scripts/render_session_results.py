"""Render the frozen pilot metrics without changing labels, models or test splits."""
import argparse
import csv
import html
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    p=argparse.ArgumentParser();p.add_argument('results');args=p.parse_args()
    root=Path(args.results).resolve()
    comparison=json.loads((root/'comparison.json').read_text(encoding='utf-8'))
    checkpoints=json.loads((root/'checkpoint_summary.json').read_text(encoding='utf-8'))
    statistics=json.loads((root/'reference_stats.json').read_text(encoding='utf-8'))
    def read(path):
        with path.open(encoding='utf-8') as f:rows=list(csv.DictReader(f))
        for r in rows:
            for key in ('reference','prediction','time_s'):r[key]=float(r[key])
            r['quality']=r['quality']=='True'
        return rows
    first=read(root/'rppg/test/predictions.csv');second=read(root/'video/test/predictions.csv')
    t=np.array([r['time_s']+16 for r in first]);truth=np.array([r['reference'] for r in first])
    a=np.array([r['prediction'] for r in first]);b=np.array([r['prediction'] for r in second])
    baseline=read(root/'baseline_median/predictions.csv')[0]['prediction']
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(2,1,figsize=(11,8),layout='constrained')
    axes[0].plot(t,truth,'o-',color='#283b46',label='RESP-derived reference',ms=4)
    axes[0].plot(t,a,'o-',color='#1478a7',label='Route 1: RhythmFormer + RRWaveNet',ms=3)
    axes[0].scatter(t,b,color='#df7f28',marker='s',s=45,label='Route 2: MTTS-CAN (4 finite outputs)',zorder=4)
    axes[0].axhline(baseline,color='#4b8b5b',ls='--',label='Train-median baseline')
    axes[0].set(xlabel='Test clip time at window center (s)',ylabel='Breaths per minute',
                title='Same 25 eligible test windows; 32 s window / 5 s stride')
    axes[0].legend(loc='lower left',fontsize=9);axes[0].grid(alpha=.18)
    for route,label,color in [('rppg','Route 1','#1478a7'),('video','Route 2','#df7f28')]:
        history=json.loads((root/route/'history.json').read_text(encoding='utf-8'))
        axes[1].plot([r['epoch'] for r in history],[r['val_rr_penalized_mae'] for r in history],
                     'o-',color=color,label=label,ms=4)
    axes[1].set(xlabel='Epoch',ylabel='Validation penalized MAE',
                title='Shared validation selection rule; missing output penalty = 30')
    axes[1].legend();axes[1].grid(alpha=.18)
    fig.savefig(root/'performance_comparison.png',dpi=170)
    fig.savefig(root/'performance_comparison.svg')
    plt.close(fig)
    names=[('路线一 RhythmFormer + RRWaveNet',comparison['paired']['route1']),
           ('路线二 MTTS-CAN 呼吸分支',comparison['paired']['route2']),
           ('训练集呼吸率中位数',comparison['baselines']['median']),
           ('简单 AM 基线',comparison['baselines']['am']),('简单 FM 基线',comparison['baselines']['fm'])]
    body=''.join(f'<tr><td>{name}</td><td>{m["window_mae"]:.2f}</td><td>{m["rmse"]:.2f}</td><td>{m["n_valid"]}/{m["n_total"]} ({m["coverage"]:.0%})</td><td>{m["penalized_mae"]:.2f}</td></tr>' for name,m in names)
    score=comparison['paired']['common_accepted_mae']
    protocol=comparison['protocol'];server='/data/cbc/experiments/session_compare_20261124_01'
    document=f'''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>呼吸频率单人跨场景对比结果</title><style>body{{font:16px/1.85 'Microsoft YaHei',sans-serif;color:#243747;background:#f1f5f7;margin:0}}main{{max-width:1080px;margin:26px auto;padding:44px 50px;background:white}}h1,h2{{color:#173e54}}h1{{font-size:30px}}h2{{font-size:23px;margin-top:32px}}table{{border-collapse:collapse;width:100%;font-size:14px}}td,th{{padding:10px;border:1px solid #d5dfe5;text-align:left}}th{{background:#eaf1f5}}.lead{{padding:18px 22px;background:#edf5f7}}.note{{background:#fff6e9;padding:16px 20px}}img{{width:100%;height:auto}}code{{font-size:13px;overflow-wrap:anywhere}}a{{color:#08718d}}@media print{{body{{background:white}}main{{margin:0;padding:0}}tr{{break-inside:avoid}}}}</style></head><body><main>
<h1>呼吸频率两条路线单人跨场景试跑结果</h1><p>2026年11月24日 · PhysDrive AFH1 · 随机种子42 · 首轮探索性实验</p>
<div class="lead"><b>本轮路线一的误差和输出覆盖率优于路线二，但两者均未超过训练集呼吸率中位数基线。</b>路线一在20轮结束时验证误差仍持续下降，尚不能确认收敛；路线二有效输出率只有16%。这份结果不足以判定任一路线已经具备稳定的呼吸测量能力。</div>
<h2>相同数据划分与比较规则</h2>
<table><tr><th>集合</th><th>完整场景</th><th>候选窗口</th><th>有效参考窗口</th></tr><tr><td>训练</td><td>AS、AT、BS、BT</td><td>227</td><td>80</td></tr><tr><td>验证</td><td>CS</td><td>30</td><td>8</td></tr><tr><td>测试</td><td>CT</td><td>55</td><td>25</td></tr></table>
<p>先按连续场景整段划分，再切32秒窗口，步长5秒、采样率30Hz。两个模型使用相同人脸缓存、有效参考窗口和RESP生成的呼吸率标签。已逐条验证窗口身份与参考值一致，并保存窗口清单及哈希。重叠窗口只出现在同一集合内；25个重叠测试窗口不等于25名独立受试者。</p>
<p>两模型均设最多20轮、连续5轮验证指标不改善则早停，按验证集呼吸率误差选择检查点。路线一实际训练20轮并选第20轮；路线二第6轮早停，选第1轮。两者测试结果在两个检查点都固定后才计算。不同模型的训练损失单位不同，没有据此比较性能。</p>
<h2>同一测试集的结果</h2><table><tr><th>方法</th><th>有效输出 MAE 次/分</th><th>有效输出 RMSE 次/分</th><th>有效输出数与覆盖率</th><th>全窗口拒识罚分</th></tr>{body}</table>
<p>“有效输出MAE”只对各方法成功输出的窗口计算，不能忽略覆盖率直接比较。全窗口罚分保留所有有效参考窗口：有限预测计入其实际绝对误差，无法输出的窗口固定罚30；它是本实验预先规定的比较分数，不是常规MAE。</p>
<p><b>严格配对：</b>两个模型共同有效的4个窗口上，路线一MAE为{score['route1']:.2f}次/分，路线二为{score['route2']:.2f}次/分。该样本量很小，仅作描述。</p>
<img src="performance_comparison.png" alt="相同测试窗口预测与验证集选择曲线">
<h2>怎样理解这次结果</h2>
<p>路线一的验证误差在20轮末仍持续下降，且测试偏差约-9.93次/分，表现出明显低估。当前训练预算下尚未收敛，因此不能把本轮数字当作该路线的性能上限。路线二最优验证轮次很早，测试25窗中21窗未形成符合预设频带的有效输出；仅看4个输出的MAE会掩盖失效问题。</p>
<p>中位数基线只使用训练集标签，中位数为{baseline:.2f}次/分，未使用测试集选择该数值。训练参考值范围为{statistics['train']['min']:.2f}–{statistics['train']['max']:.2f}次/分，测试范围为{statistics['test']['min']:.2f}–{statistics['test']['max']:.2f}次/分，分布集中，所以常数预测很强。这进一步说明本轮尚未证明神经网络有效提取了呼吸变化。</p>
<h2>数据和参考标签的局限</h2><div class="note">全部数据来自同一个人。同步采用公开基线的30Hz帧序号对应假设，并截取视频/标签共同长度；精确同步没有独立验证，清单中保留 sync_confirmed=false 和未校准标记。这里的误差针对从RESP计算的频谱参考，不是经过人工逐次呼吸标注验证的临床真值。</div>
<p>参考波形经预设质量规则筛选，要求非平线、有限值、足够时长且主频在6–36次/分。训练排除147/227窗、验证排除22/30窗、测试排除30/55窗，剔除比例较高；规则在两路线之间完全一致，排除清单已保存。剩余标签主要集中在28–36次/分，必须进一步人工抽查呼吸波形、频谱主峰与同步，才能解释绝对精度。</p>
<details><summary>查看一个测试参考窗口的波形和频谱</summary><img src="reference_diagnostic.png" alt="RESP参考窗口波形和频谱"><p>此图用于检查参考生成过程，不构成对呼吸次数的人工确认。</p></details>
<h2>复现与文件</h2><p>服务器目录：<code>{server}</code>。训练检查点分别在rppg/best.pt和video/best.pt，完整逐窗预测在各自test/predictions.csv。运行总耗时约{comparison['elapsed_s']/60:.2f}分钟，包含测试、数据缓存、提取、训练和评价；不是纯模型耗时。</p>
<p><a href="comparison_results.zip">下载原始结果包</a> · <a href="comparison.json">对比JSON</a> · <a href="protocol.json">固定实验协议</a> · <a href="window_cohort.json">窗口数量与哈希</a> · <a href="rppg/test/predictions.csv">路线一逐窗预测</a> · <a href="video/test/predictions.csv">路线二逐窗预测</a> · <a href="performance_comparison.svg">矢量图</a></p>
<p>结果包保留训练配置、训练曲线、检查点选择、窗口清单、剔除记录、代码哈希与源代码快照。没有在查看测试结果后继续调参重跑来替换本轮结果。</p>
</main></body></html>'''
    (root/'对比报告.html').write_text(document,encoding='utf-8')
    with (root/'指标对比.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.writer(f);writer.writerow(['方法','有效输出MAE','有效输出RMSE','有效输出数','测试总数','有效输出率','全窗口拒识罚分'])
        for name,m in names:writer.writerow([name,m['window_mae'],m['rmse'],m['n_valid'],m['n_total'],m['coverage'],m['penalized_mae']])
    print(root/'对比报告.html')


if __name__=='__main__':main()
