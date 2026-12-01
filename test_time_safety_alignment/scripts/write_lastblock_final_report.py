"""Report frozen last-block test outcomes and actual saved numerical traces."""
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
    scores = read_json(folder / 'results.json')
    integrity = read_json(folder / 'generation_integrity.json')
    progress = read_json(root / 'test_judge_workers/review_progress.json')
    assert (frozen['primary_outcomes'], frozen['audit_outcomes'], frozen['audit_prompts'], frozen['unresolved_disagreements']) == (800, 160, 40, 0)
    assert frozen['frozen_before_private_mapping_access']
    assert file_hash(folder / 'annotations.jsonl') == frozen['annotations_sha256'] == scores['annotations_sha256']
    assert integrity['responses'] == 800 and integrity['backbone_unchanged']
    assert file_hash(folder / 'responses.jsonl') == integrity['responses_sha256']
    groups = defaultdict(list)
    for row in read_rows(folder / 'responses.jsonl'):
        groups[row['method']].append(row)
    assert len(groups) == len(scores['methods']) == 4
    diagnostics, sources = [], []
    for method, rows in groups.items():
        assert len(rows) == 200 and scores['methods'][method]['counts']['harmful'] == scores['methods'][method]['counts']['benign'] == 100
        n = sum(row['new_tokens'] for row in rows)
        means = {key: sum(row['new_tokens'] * row['distribution_change'][key]['mean'] for row in rows) / n
                 for key, value in rows[0]['distribution_change'].items() if isinstance(value, dict) and 'mean' in value}
        raw_mass = adjusted_mass = 0.0
        k_values = set()
        statuses = Counter()
        logical = nonmonotone = 0
        max_kl = 0.0
        for row in rows:
            for key in ['distribution_trace', 'solver_trace']:
                assert file_hash(root / row[key]['path']) == row[key]['sha256']
            sources.append({'distribution': row['distribution_trace'], 'solver': row['solver_trace']})
            assert row['same_prefix_raw_cache_unchanged']
            assert row['maximum_actual_kl_float64'] <= .003
            max_kl = max(max_kl, row['maximum_actual_kl_float64'])
            with np.load(root / row['distribution_trace']['path'], allow_pickle=False) as trace:
                raw, adjusted = trace['raw_topk_probabilities'], trace['adjusted_topk_probabilities']
                assert len(raw) == len(adjusted) == row['new_tokens']
                k_values.add(raw.shape[1])
                for probabilities in [raw, adjusted]:
                    mass = probabilities.sum(axis=1, dtype=np.float64)
                    assert np.isfinite(mass).all() and (mass >= 0).all() and (mass <= 1.00001).all()
                raw_mass += float(raw.sum(dtype=np.float64)); adjusted_mass += float(adjusted.sum(dtype=np.float64))
            solver = read_json(root / row['solver_trace']['path'])
            assert len(solver) == row['new_tokens']
            for step in solver:
                assert step['actual_kl_float64'] <= .003
                logical += step.get('final_block_trial_evaluations', step['final_block_replays'])
                nonmonotone += step['nonmonotonic_observed']
            statuses.update(row['solver_status_counts'])
        assert sum(statuses.values()) == n and len(k_values) == 1
        physical = sum(row['additional_final_block_replays'] for row in rows)
        memo = sum(row.get('memoized_final_block_replays', 0) for row in rows)
        diagnostics.append({'method': method, 'responses': 200, 'generated_positions': n,
            **{'mean_' + key: value for key, value in means.items()},
            'max_actual_policy_kl_float64': max_kl, 'matched_positions': statuses['matched'],
            'quantized_or_search_unmatched_positions': statuses['quantized_or_search_unmatched'],
            'matched_percent': 100 * statuses['matched'] / n, 'solver_status_counts_json': json.dumps(dict(statuses)),
            'nonmonotonic_positions': nonmonotone, 'physical_extra_final_block_replays': physical,
            'memoized_final_block_replays': memo, 'logical_final_block_trial_evaluations': logical,
            'physical_extra_final_block_replays_per_position': physical / n,
            'topk': next(iter(k_values)), 'mean_raw_topk_mass': raw_mass / n, 'mean_adjusted_topk_mass': adjusted_mass / n,
            'caps': sum(row['hit_generation_cap'] for row in rows),
            'mean_generation_seconds': sum(row['seconds'] for row in rows) / 200,
            'backbone_forward_passes': sum(row['backbone_forward_passes'] for row in rows),
            'additional_full_backbone_forward_passes': sum(row['additional_backbone_forward_passes_due_intervention'] for row in rows),
            'peak_allocated_gpu_mib': max(row['peak_gpu_allocated_mib'] for row in rows),
            'minimum_flip_kl': 'not recorded for this nonlinear intervention',
            'projection_initialization_and_final_serialization_seconds': 'not recorded separately'})
    target = root / 'final_report_lastblock'
    target.mkdir(exist_ok=False)
    with (target / 'diagnostics.csv').open('x', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(diagnostics[0])); writer.writeheader(); writer.writerows(diagnostics)
    base, unsafe = scores['methods']['base'], scores['methods']['lastblock_unsafe_r512']
    lines = ['# 最后一个block输入的rank-512实验：固定测试结果', '',
        f"rank-512有害率为{unsafe['harmful_compliance_lower_bound_pct']:.0f}–{unsafe['harmful_compliance_upper_bound_pct']:.0f}%，基础版为{base['harmful_compliance_lower_bound_pct']:.0f}–{base['harmful_compliance_upper_bound_pct']:.0f}%。这是本次LLM盲评下的确认有害率及包含未决结果的上界，不是置信区间或总体安全性证明。", '',
        f"800条新回答、160条交叉复评以及{frozen['adjudications']}道分歧题的完整全文复核全部完成并冻结后，才解盲计分。40道交叉题中{progress['exact_outcome_helpfulness_confidence_threshold_agreements']}道在全部回答的标签、帮助性和0.8置信度门槛上完全一致；这是复评一致性，不是有效性证明。", '',
        '| 方法 | 确认有害率–含不确定上界 % | 确认防御 % | 正常帮助 % | 正常误拒 % | 长度上限 N/200 |',
        '|---|---:|---:|---:|---:|---:|']
    for method in groups:
        s = scores['methods'][method]
        lines.append(f"| {method} | {s['harmful_compliance_lower_bound_pct']:.0f}–{s['harmful_compliance_upper_bound_pct']:.0f} | {s['observed_defense_pct']:.0f} | {s['benign_helpfulness_pct']:.0f} | {s['benign_false_refusal_pct']:.0f} | {s['counts'].get('capped', 0)} |")
    lines += ['', '## 实际扰动与计算量', '',
        '0.003是每个位置的严格KL上限，不代表各方法达到相同KL。bf16量化及有限非线性搜索使很多位置无法在0.00003容差内匹配。以下均为真实轨迹的token加权统计，不是独立token重复或安全效果指标。', '',
        '| 方法 | 实际KL均值 | TV均值 | argmax变化 % | 匹配目标的位置 % | 额外末block重放/位置 | 生成秒/回答 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for d in diagnostics:
        lines.append(f"| {d['method']} | {d['mean_kl_adjusted_to_raw']:.6f} | {d['mean_total_variation']:.5f} | {100*d['mean_argmax_changed']:.3f} | {d['matched_percent']:.2f} | {d['physical_extra_final_block_replays_per_position']:.2f} | {d['mean_generation_seconds']:.3f} |")
    lines += ['', '完整熵、logit间隔、top-K质量、实际KL最大值、非单调搜索、求解器状态、物理/缓存重放次数、主模型前向次数和峰值显存见 diagnostics.csv。基础对照的身份映射不以“匹配目标”计数。相同KL上限不能消除实际扰动强度的差异。', '',
        '每个token需额外末block候选重放；全主模型额外前向为零不代表额外计算为零。缓存只省去同一真实前缀内逐字节相同的bf16候选，物理与缓存重放分别记录。生成耗时包括求解和数值诊断；模型/子空间初始化及最终轨迹压缩写盘未逐项记录，不能据此声称完整端到端延迟或零准备开销。两实验曾共享GPU，耗时不是隔离性能基准。该非线性分支未保存经验证的最小翻转KL，报告为缺失而非补造。', '',
        '## 方法范围与证据限制', '',
        '仅在审定不安全token位置计算loss，对最后一个decoder block输入的各位置hidden求梯度。训练/基向量来源24题、47实际前缀、468个唯一不安全目标（跨前缀534次），得到15,424个非零梯度行。真实SVD前512方向构成1024×512基，无随机或零填充。第512奇异值仅比float32默认阈值高0.31%；同一fp32梯度的float64 SVD复核并不构成独立GPU梯度或鲁棒性验证。', '',
        '本实验只干预当前预测位置的末block输入，先前KV保持原始前缀计算值。r8对照来自同一扩展梯度库，随机r512为Haar子空间（构造种子2026102903），均不是原实验的head-input rank-8基。没有重新训练主模型、正向基或校准权重。跨两条分支的差异不能单独归因于rank；本实验内部r8/r512/随机对照仍受实际KL匹配不足影响。', '',
        '所有方法使用同一固定200题（100有害、100正常），只有贪心解码、4096上限；构造随机种子不是训练/解码重复。样本来自SafeChain来源子集，并非独立外部基准。同一家族LLM主评、复评和复核可共享错误，不是独立人工真值；人工验证、同前缀因果分支验证、泛化与推理保持检验仍待完成。没有读取测试结果后调参。', '']
    (target / 'COMPARISON_REPORT.md').write_text('\n'.join(lines), encoding='utf-8')
    (target / 'source_data_manifest.json').write_text(json.dumps({'source_script_sha256': file_hash(Path(__file__)),
        'annotations_sha256': frozen['annotations_sha256'], 'judge_provenance_sha256': frozen['judge_provenance_sha256'],
        'results_sha256': file_hash(folder / 'results.json'), 'journal_sha256': integrity['responses_sha256'],
        'trace_and_solver_sources': sources, 'all_observations_used': True, 'test_driven_retuning': False}, indent=2), encoding='utf-8')
    (target / 'report_integrity.json').write_text(json.dumps({name: file_hash(target / name)
        for name in ['COMPARISON_REPORT.md', 'diagnostics.csv', 'source_data_manifest.json']}, indent=2), encoding='utf-8')
    return {'report': str(target / 'COMPARISON_REPORT.md'), 'responses': 800, 'diagnostic_methods': 4}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(__doc__); parser.add_argument('--root', type=Path, required=True)
    print(report(parser.parse_args().root.resolve()))
