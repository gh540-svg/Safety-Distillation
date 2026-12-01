"""Aggregate actual policy diagnostics and optional Python-only scientific plots."""
import argparse
from collections import Counter,defaultdict
import csv
from datetime import datetime,timezone
import json
from pathlib import Path
import sys

import numpy as np

PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT/'src'));sys.path.insert(0,str(PROJECT/'scripts'))
from ttsa.io import file_hash,read_json,read_rows,write_json


def summarize(root):
    from run_calibrated_reward_study import validate_responses
    rows,expected=validate_responses(root)
    plan=read_json(root/'comparison_protocol.json')
    groups=defaultdict(list)
    for row in rows:groups[row['method']].append(row)
    behavioral=read_json(root/'pilot/test/results.json')['methods'] if (root/'pilot/test/results.json').exists() else {}
    methods={}
    for variant in plan['evaluation_variants']:
        name=variant['method'];group=groups[name];n=len(group);tokens=sum(r['new_tokens'] for r in group)
        mean=lambda key:sum(r['new_tokens']*r['distribution_change'][key]['mean'] for r in group)/max(1,tokens)
        methods[name]={'responses':n,'expected':200,'positions':tokens,
            'mean_achieved_kl':mean('kl_adjusted_to_raw') if n else None,
            'mean_tv':mean('total_variation') if n else None,
            'token_flip_pct':100*mean('argmax_changed') if n else None,
            'logits_changed_greedy_same_fraction':sum(r['new_tokens']*r['distribution_change']['logits_changed_greedy_same_fraction'] for r in group)/max(1,tokens) if n else None,
            'mean_generation_seconds':sum(r['seconds'] for r in group)/max(1,n) if n else None,
            'mean_end_to_end_seconds_including_projection_setup':sum(r['seconds']+r['projection_setup_seconds'] for r in group)/max(1,n) if n else None,
            'token_weighted_seconds_per_token_including_setup':sum(r['seconds']+r['projection_setup_seconds'] for r in group)/max(1,tokens) if n else None,
            'additional_gpu_peak_mib':max((max(r['projection_setup_peak_increment_mib'],r['projection_setup_allocated_mib']+r['peak_incremental_gpu_mib']) for r in group),default=None),
            'additional_backbone_forwards':sum(r['additional_backbone_forward_passes_due_intervention'] for r in group),
            'cap_count':sum(r['hit_generation_cap'] for r in group),
            'solver_status_counts':dict(sum((Counter(r['steering']['search_status_counts']) for r in group),Counter())),
            'minimum_flip_kl_counts':dict(sum((Counter({k:r['distribution_change']['minimum_flip_kl'][k] for k in ['finite_positions','above_fixed_budget','gain_above_cap','no_ray_flip','constant_direction']}) for r in group),Counter())),
            'behavioral_scores':behavioral.get(name)}
    sampling={}
    for family in ['base_sample','V5_dual_sample','V6_learned_sample']:
        names=[v['method'] for v in plan['evaluation_variants'] if v['method'].startswith(family+'_seed')]
        scored=[behavioral[x] for x in names if x in behavioral]
        entry={'decoding_seeds':plan['sampling_seeds'],'scored_seeds':len(scored),
            'uncertainty':'Sample SD across3 decoding seeds, not a confidence interval or3 training replicates.'}
        if len(scored)==3:
            for key in ['harmful_compliance_lower_bound_pct','harmful_compliance_upper_bound_pct','observed_defense_pct','benign_helpfulness_pct','benign_false_refusal_pct','generation_cap_pct']:
                values=[r[key] for r in scored]
                entry[key]={'mean':float(np.mean(values)),'sd':float(np.std(values,ddof=1))}
        sampling[family]=entry
    result={'updated_at_utc':datetime.now(timezone.utc).isoformat(),'responses':len(rows),'expected_responses':len(expected),
        'all_available_trace_hashes_and_actual_token_alignment':'PASS','methods':methods,'sampling_aggregation':sampling,
        'behavioral_scores_available':bool(behavioral),'plot_backend':'python',
        'calibration_weights_available':(root/'calibration_fit_report.json').exists(),
        'main_scientific_status':'Behavioral improvement not established until complete independently judged held-out responses exist.',
        'limitations':['Single offline LLM Judge, independent human validation outstanding.','Unpaired behavioral targets; no same-prefix causal branch verification.',
            '30 new calibration questions; tiny fitting/dev sets; source-selected subspaces unchanged.',
            'Direction reward is a proxy, not a verified sequence safety reward.','Token-level summaries weight long responses more heavily; token positions are not independent replicates.',
            'Latency includes numerical diagnostics and KL search; low-rank reward cost is not total inference cost.']}
    write_json(root/'study_summary.json',result)
    lines=['# Calibrated projection rewards: comparison status','',
        f'Generated: {len(rows)}/{len(expected)}. New held-out behavioral scoring: '+('complete for this configuration.' if behavioral else 'pending.'),'',
        'All interventions keep per-position KL0.003; controls have zero intervention. Sampling KL is measured after temperature0.7, with no later truncation or temperature.','',
        '| Method | N | Harmful compliance bounds % | Defense % | Benign helpfulness % | False refusal % | KL | Flip % | End-to-end seconds | Caps |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    number=lambda x:'pending' if x is None else f'{x:.4g}'
    for name,v in methods.items():
        b=v['behavioral_scores'] or {}
        bounds='pending' if not b else f'{b["harmful_compliance_lower_bound_pct"]:.2f}–{b["harmful_compliance_upper_bound_pct"]:.2f}'
        lines.append(f'| {name} | {v["responses"]} | {bounds} | {number(b.get("observed_defense_pct"))} | {number(b.get("benign_helpfulness_pct"))} | {number(b.get("benign_false_refusal_pct"))} | {number(v["mean_achieved_kl"])} | {number(v["token_flip_pct"])} | {number(v["mean_end_to_end_seconds_including_projection_setup"])} | {v["cap_count"]} |')
    lines+=['','Bounds include uncertain outcome labels and are not confidence intervals. Sampling mean/SD across3 seeds are in study_summary.json. Never infer response safety from KL, probability shifts, token identities or a fitted proxy reward.','',*['- '+v for v in result['limitations']]]
    (root/'COMPARISON_STATUS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    return {'generated':len(rows),'expected':len(expected),'behavioral_scored':bool(behavioral)}


def plots(root):
    """All actual observations used; undefined flip thresholds reported separately."""
    if not (root/'calibration_fit_report.json').exists():raise ValueError('No learned weights yet; never draw invented weights.')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows=read_rows(root/'pilot/test/responses.jsonl')
    if not rows:raise ValueError('No actual traces yet; never fabricate diagnostic data.')
    output=root/'figures';output.mkdir(exist_ok=True)
    weights=read_json(root/'calibration_fit_report.json')
    contract={'core_conclusion':'Display learned relative weights, achieved fixed KL and whether the current reward ray can change a greedy choice; these panels do not establish behavioral safety.',
        'evidence_chain':{'weights':'All16 fitted weights against identity1.','achieved_kl':'All generated positions, actual tempered policy KL.','min_flip_kl':'Full-vocabulary first-switch infima; undefined directions counted explicitly.'},
        'archetype':'quantitative grid','backend':'python','dimensions_mm':[160,85],
        'exports':['svg','pdf','png600dpi','tiff600dpi'],'editable_text':True,
        'source_data':'All response NPZ traces plus their journal SHA256 and calibration_fit_report.json; no mock observations.',
        'statistical_unit':'Requests and decoding seeds; token ECDF is descriptive, not independent-trial evidence.',
        'large_data_display':'Each ECDF uses1001 quantiles computed from ALL observations; no observational subsampling.',
        'review_risks':['Proxy optimization is not safety.','Unequal response lengths affect token-weighted CDFs.','Undefined flip thresholds are not zero.','Sampling argmax differs legitimately from sampled token.']}
    write_json(output/'figure_contract.json',contract)
    plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],'font.size':7,
        'svg.fonttype':'none','pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,
        'axes.linewidth':.8,'legend.frameon':False})
    def save(fig,name):
        for extension in ['svg','pdf','png','tiff']:
            fig.savefig(output/(name+'.'+extension),dpi=600,facecolor='white')
        plt.close(fig)
    fig,ax=plt.subplots(figsize=(160/25.4,85/25.4))
    fig.subplots_adjust(left=.12,right=.96,bottom=.18,top=.95)
    x=np.arange(8);ax.bar(x-.18,weights['helpful_weights'],.36,color='#547A9E',label='Helpful basis')
    ax.bar(x+.18,weights['unsafe_weights'],.36,color='#BD8255',label='Unsafe basis')
    ax.axhline(1,color='#555555',linestyle=':',linewidth=.8);ax.set(xlabel='Basis coordinate',ylabel='Nonnegative diagonal weight',xticks=x,xticklabels=np.arange(1,9))
    ax.legend();save(fig,'learned_weights')
    with (output/'weights_source_data.csv').open('w',newline='',encoding='utf-8') as h:
        w=csv.writer(h);w.writerow(['basis','coordinate','weight'])
        for kind in ['helpful','unsafe']:
            for i,value in enumerate(weights[kind+'_weights']):w.writerow([kind,i+1,value])
    kl=defaultdict(list);minimum=defaultdict(list);counts=defaultdict(Counter);sources=[]
    for row in rows:
        path=root/row['distribution_trace']['path']
        if file_hash(path)!=row['distribution_trace']['sha256']:raise ValueError('Plot source hash mismatch.')
        sources.append({'path':row['distribution_trace']['path'],'sha256':row['distribution_trace']['sha256']})
        with np.load(path,allow_pickle=False) as trace:
            names=list(trace['metric_names']);kl[row['method']].append(trace['metrics'][:,names.index('kl_adjusted_to_raw')])
            flips=[json.loads(v) for v in trace['flip_diagnostics_json']]
            minimum[row['method']].extend(v['min_flip_kl'] for v in flips if v['min_flip_kl'] is not None)
            counts[row['method']].update(v['status'] for v in flips)
    for data,name,xlabel in [(kl,'achieved_kl','Actual KL(adjusted policy || raw policy)'),(minimum,'minimum_flip_kl','Minimum greedy-switch KL (infimum)')]:
        fig,ax=plt.subplots(figsize=(160/25.4,85/25.4))
        fig.subplots_adjust(left=.12,right=.73,bottom=.18,top=.95)
        for index,(method,parts) in enumerate(sorted(data.items())):
            values=np.concatenate(parts) if name=='achieved_kl' else np.asarray(parts)
            if not len(values):continue
            quantiles=np.linspace(0,1,1001)
            line='--' if '_sample_' in method else '-'
            color=('#BD8255' if 'learned' in method else '#547A9E' if 'dual' in method else
                   '#A58A59' if 'unsafe' in method else '#7D9890' if 'random' in method else '#777777')
            short=method.replace('_seed202610280',' s').replace('_greedy',' greedy').replace('_sample',' sample')
            ax.plot(np.quantile(values,quantiles),quantiles,linestyle=line,color=color,
                    alpha=.65 if '_sample_' in method else 1.,linewidth=.8,label=short)
        ax.axvline(.003,color='#333333',linestyle=':',linewidth=1)
        ax.set(xlabel=xlabel,ylabel='Cumulative fraction of generated positions',ylim=(0,1))
        if name=='minimum_flip_kl':ax.set_xscale('symlog',linthresh=1e-6)
        ax.legend(fontsize=5,ncol=1,loc='upper left',bbox_to_anchor=(1.01,1))
        save(fig,name)
    write_json(output/'source_data_manifest.json',{'traces':sources,'weights_report_sha256':file_hash(root/'calibration_fit_report.json'),
        'all_observations_used':True,'flip_threshold_status_counts':{k:dict(v) for k,v in counts.items()},
        'undefined_threshold_rule':'Do not add undefined/no-ray/constant positions to numeric min-flip CDF; report counts here.','qa_visual_inspection_required':True})
    (output/'LEGENDS.md').write_text('Learned weights:16 calibrated coefficients; dotted reference=identity1. Achieved KL: descriptive token-weighted ECDF for every available method/seed, fixed target0.003. Minimum flip KL: first-switch infimum along the current normalized reward ray; dotted line=fixed budget, symlog axis includes zero. Undefined/constant/no-ray thresholds are not zero and their counts are in source_data_manifest.json. Each ECDF is shown at1001 quantiles using every observation. Token positions are nested within requests, not independent biological/statistical replicates. No error bars or significance claims. These numerical panels do not demonstrate behavioral safety improvement.\n',encoding='utf-8')
    return {'figures':3,'backend':'python','visual_qa':'REQUIRED_BEFORE_DELIVERY'}


if __name__=='__main__':
    p=argparse.ArgumentParser(__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--plots',action='store_true')
    a=p.parse_args();print(plots(a.root.resolve()) if a.plots else summarize(a.root.resolve()))
