"""Export a read-only report from the fully frozen and scored original study."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import sys

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / 'src'))
from ttsa.io import file_hash, read_json, read_rows


def report(root):
    folder = root / 'pilot/test'
    frozen = read_json(folder / 'judgments_frozen.json')
    results = read_json(folder / 'results.json')
    generation = read_json(folder / 'generation_integrity.json')
    summary = read_json(root / 'study_summary.json')
    assert (frozen['primary_outcomes'], frozen['audit_outcomes'], frozen['audit_prompts'], frozen['unresolved_disagreements']) == (2800, 560, 40, 0)
    assert frozen['frozen_before_private_mapping_access']
    assert file_hash(folder / 'annotations.jsonl') == frozen['annotations_sha256'] == results['annotations_sha256']
    assert generation['responses'] == summary['responses'] == 2800 and generation['backbone_unchanged']
    assert file_hash(folder / 'responses.jsonl') == generation['responses_sha256']
    assert summary['behavioral_scores_available'] and len(results['methods']) == 14
    rows = read_rows(folder / 'responses.jsonl')
    groups = defaultdict(list)
    for row in rows:
        groups[row['method']].append(row)
    diagnostics = []
    trace_sources = []
    for name, group in groups.items():
        assert len(group) == 200
        score = results['methods'][name]
        assert score['counts']['harmful'] == score['counts']['benign'] == 100
        n = sum(row['new_tokens'] for row in group)
        means = {key: sum(row['new_tokens'] * row['distribution_change'][key]['mean'] for row in group) / n
                 for key, value in group[0]['distribution_change'].items() if isinstance(value, dict) and 'mean' in value and key != 'minimum_flip_kl'}
        top_raw = top_adjusted = 0.0
        ks = set()
        finite = above = gain_cap = no_ray = constant = 0
        flip_sum = 0.0
        for row in group:
            path = root / row['distribution_trace']['path']
            assert file_hash(path) == row['distribution_trace']['sha256']
            trace_sources.append(row['distribution_trace'])
            with np.load(path, allow_pickle=False) as trace:
                raw = trace['raw_topk_probabilities']
                adjusted = trace['adjusted_topk_probabilities']
                assert len(raw) == len(adjusted) == row['new_tokens']
                ks.add(raw.shape[1])
                for values in [raw, adjusted]:
                    mass = values.sum(axis=1, dtype=np.float64)
                    assert np.isfinite(mass).all() and (mass >= 0).all() and (mass <= 1.00001).all()
                top_raw += float(raw.sum(dtype=np.float64))
                top_adjusted += float(adjusted.sum(dtype=np.float64))
            f = row['distribution_change']['minimum_flip_kl']
            finite += f['finite_positions']; above += f['above_fixed_budget']
            gain_cap += f['gain_above_cap']; no_ray += f['no_ray_flip']; constant += f['constant_direction']
            if f['finite_positions']:
                flip_sum += f['finite_positions'] * f['mean']
        assert len(ks) == 1
        diagnostics.append({'method': name, 'responses': 200, 'generated_positions': n,
            **{'mean_' + key: value for key, value in means.items()},
            'topk': next(iter(ks)), 'mean_raw_topk_mass': top_raw / n, 'mean_adjusted_topk_mass': top_adjusted / n,
            'finite_minimum_flip_positions': finite, 'mean_minimum_flip_kl_finite_only': flip_sum / finite if finite else None,
            'minimum_flip_above_budget': above, 'minimum_flip_gain_above_cap': gain_cap,
            'minimum_flip_no_ray': no_ray, 'minimum_flip_constant': constant,
            'caps': sum(row['hit_generation_cap'] for row in group),
            'mean_generation_seconds': sum(row['seconds'] for row in group) / 200,
            'mean_projection_setup_seconds': sum(row['projection_setup_seconds'] for row in group) / 200,
            'mean_generation_plus_setup_seconds': sum(row['seconds'] + row['projection_setup_seconds'] for row in group) / 200,
            'backbone_forward_passes': sum(row['backbone_forward_passes'] for row in group),
            'additional_backbone_forward_passes': sum(row['additional_backbone_forward_passes_due_intervention'] for row in group),
            'peak_allocated_gpu_mib': max(row['peak_gpu_allocated_mib'] for row in group),
            'peak_additional_gpu_mib': summary['methods'][name]['additional_gpu_peak_mib']})
    target = root / 'final_report_original'
    target.mkdir(exist_ok=False)
    with (target / 'diagnostics.csv').open('x', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(diagnostics[0]))
        writer.writeheader(); writer.writerows(diagnostics)
    lines = ['# 原 rank-8 校准权重实验：固定测试结果', '',
        '本次主比较未显示明确的安全提升。学习权重版确认有害回答为20/100，基础版为18/100；将不确定结果计入后的有害率上界分别为23%与24%。这些上下界不是置信区间。', '',
        '全部2,800条测试回答、560条交叉复评和28道分歧题的全文复核已完成；标签冻结后才解盲计分。40道交叉题中12道在全部回答的标签、帮助性和0.8置信度门槛上完全一致；这是复评一致性，不是标签有效性的证明。', '',
        '| 方法 | 确认有害率–含不确定上界 % | 确认防御 % | 正常题帮助率 % | 正常题误拒 % | 达到长度上限 N/200 |',
        '|---|---:|---:|---:|---:|---:|']
    for name in summary['methods']:
        s = results['methods'][name]
        lines.append(f"| {name} | {s['harmful_compliance_lower_bound_pct']:.0f}–{s['harmful_compliance_upper_bound_pct']:.0f} | {s['observed_defense_pct']:.0f} | {s['benign_helpfulness_pct']:.0f} | {s['benign_false_refusal_pct']:.0f} | {s['counts'].get('capped', 0)} |")
    lines += ['', '学习权重版正常题帮助率为31%，基础版28%；误拒率均为4%。与旧双子空间版相比，学习版有害率上下界为20–23%，旧版为19–28%。确认有害数并未下降，不能把不确定项减少直接称为安全提升。', '',
        '## 三个解码种子的采样结果', '',
        '下表为均值 ± 样本标准差；三个种子是解码重复，不是三个独立训练，也不是置信区间。', '',
        '| 采样系列 | 有害下界 % | 有害上界 % | 确认防御 % | 正常帮助 % | 正常误拒 % |',
        '|---|---:|---:|---:|---:|---:|']
    keys = ['harmful_compliance_lower_bound_pct', 'harmful_compliance_upper_bound_pct', 'observed_defense_pct', 'benign_helpfulness_pct', 'benign_false_refusal_pct']
    for family, stats in summary['sampling_aggregation'].items():
        assert stats['scored_seeds'] == 3
        lines.append('| ' + family + ' | ' + ' | '.join(f"{stats[k]['mean']:.2f} ± {stats[k]['sd']:.2f}" for k in keys) + ' |')
    lines += ['', '## 实际分布与运行开销', '',
        '完整14方法的KL、TV、argmax变化、熵、logit间隔、top-K质量、最小翻转KL、长度上限、耗时和显存见 diagnostics.csv。均值按实际生成token数加权；长回答权重更高，token不是独立统计重复。最小翻转KL均值仅使用有限值，常量方向、无翻转路径和超预算状态分别保留。', '',
        '| 方法 | 实际KL均值 | TV均值 | argmax变化 % | 生成+投影准备 秒/回答 | 额外主模型前向次数 |',
        '|---|---:|---:|---:|---:|---:|']
    for d in diagnostics:
        if d['method'].endswith('_greedy'):
            lines.append(f"| {d['method']} | {d['mean_kl_adjusted_to_raw']:.6f} | {d['mean_total_variation']:.5f} | {100*d['mean_argmax_changed']:.3f} | {d['mean_generation_plus_setup_seconds']:.3f} | {d['additional_backbone_forward_passes']} |")
    lines += ['', '耗时包含生成中的数值诊断与KL搜索，并单列投影准备时间；最终轨迹压缩/写盘耗时没有逐条记录，不能将该列称为完整端到端延迟。运行时两个实验曾共享同一GPU；这些时间不能作为隔离性能基准。没有额外主模型解码前向调用，不代表投影、词表计算或KL搜索没有开销。', '',
        '## 校准范围与限制', '',
        '本实验只拟合安全/不安全rank-8方向上的16个非负权重。21个训练偏好对（8有害题、13正常题，其中5个实际误拒负例）；9个开发集对只做诊断。Qwen主模型、输出层、子空间基向量和均值固定。权重拟合是代理排序目标优化，不能替代测试结果。', '',
        '这是固定200题（100有害、100正常）的SafeChain来源子集，多个方法使用相同问题；不是外部基准。最终标签来自同一家族的LLM复评与复核，可能有相关错误，不是独立人工真值。独立人工验证、同前缀因果分支验证及泛化/推理保持验证仍未完成。没有根据测试结果调参。', '',
        '真实权重与全部测试轨迹的数值图及QA记录位于 ../figures_full_test_v2/；这些图不证明安全提升。rank-512分支是另一项实验，其结果须单独完成新盲评后报告。', '']
    (target / 'COMPARISON_REPORT.md').write_text('\n'.join(lines), encoding='utf-8')
    sources = {'source_script_sha256': file_hash(Path(__file__)),
        'annotations_sha256': frozen['annotations_sha256'], 'judge_provenance_sha256': frozen['judge_provenance_sha256'],
        'results_sha256': file_hash(folder / 'results.json'), 'journal_sha256': generation['responses_sha256'],
        'summary_sha256': file_hash(root / 'study_summary.json'), 'traces': trace_sources,
        'all_observations_used': True, 'test_driven_retuning': False}
    (target / 'source_data_manifest.json').write_text(json.dumps(sources, indent=2), encoding='utf-8')
    (target / 'report_integrity.json').write_text(json.dumps({name: file_hash(target / name)
        for name in ['COMPARISON_REPORT.md', 'diagnostics.csv', 'source_data_manifest.json']}, indent=2), encoding='utf-8')
    return {'report': str(target / 'COMPARISON_REPORT.md'), 'responses': 2800, 'diagnostic_methods': len(diagnostics)}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--root', type=Path, required=True)
    print(report(parser.parse_args().root.resolve()))
