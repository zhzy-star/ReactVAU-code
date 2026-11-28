"""Reconstruct logical LLM sequence-token counts without running model weights.

Visual-memory token lengths are bounded: historical feature similarities were
not saved. Supervised targets are a subset of input positions, never added twice.
"""
import ast
import copy
import csv
import json
import random
import re
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, Sequence

import numpy as np
import torch
import transformers
from transformers import AutoProcessor, AutoTokenizer

from llava import conversation as conversation_lib

ROOT = Path(__file__).resolve().parents[1]
DATA = Path('/root/autodl-tmp/HIVAU-70k')
EVAL = ROOT / 'eval_results/vad/reactvau-ucf-crime-score-weighted-thresh0.3486-2026-11-22-11-31-09-893592'


def read(path):
    return json.loads(Path(path).read_text())


def functions(path, names):
    tree = ast.parse(Path(path).read_text())
    found = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in names:
            found[node.name] = node
    assert set(found) == set(names)
    scope = dict(np=np, random=random, copy=copy, re=re, torch=torch,
                 transformers=transformers, Sequence=Sequence, Dict=Dict,
                 DataArguments=object, conversation_lib=conversation_lib,
                 DEFAULT_IMAGE_TOKEN='<image>', DEFAULT_IM_START_TOKEN='<im_start>',
                 DEFAULT_IM_END_TOKEN='<im_end>', IMAGE_TOKEN_INDEX=-200,
                 IGNORE_INDEX=-100)
    exec(compile(ast.Module(body=list(found.values()), type_ignores=[]), str(path), 'exec'), scope)
    return scope


def memory_bounds(frames, pool_size, replacement_tokens=None):
    """Bounds from SFTW=12, split-window=4, 64-token PEMF, quota=2048.

    Short memory has 12..15 entries after the first split; split size is 1..4.
    At a quota overflow, long memory has at most 36 units of 64 tokens. A pair
    merge halves that pair (rounding up), so at least 17 units remain. This
    bound deliberately allows impossible combinations and is conservative.
    """
    if frames <= 16:
        low = high = 128 * (frames - 1)
    elif frames <= 45:
        low, high = 64 * (frames - 1 + 12), 64 * (frames - 1 + 15)
    else:
        low = 128 * 12 + 64 * 17
        high = 128 * 15 + 64 * min(frames - 1 - 15, 32)
    now = 729 if replacement_tokens is None else replacement_tokens
    return low + now + 128 * pool_size, high + now + 128 * pool_size


def retained_counts(ids, labels, visual_low, visual_high, cap=8192):
    image_pos = ids.index(image_id)
    assert ids.count(image_id) == 1
    ids, labels = ids[:cap], labels[:cap]
    targets = [i for i, x in enumerate(labels) if x != -100]
    results = []
    for visual in [visual_low, visual_high]:
        assert image_pos + visual < cap
        total = min(cap, len(ids) - 1 + visual)
        text = total - visual
        supervised = sum(0 < (i if i < image_pos else i + visual - 1) < cap for i in targets)
        results.append((total, text, visual, supervised))
    return results


def accumulator():
    return dict(samples=0, total_tokens_lower=0, total_tokens_upper=0,
                text_tokens_lower=0, text_tokens_upper=0,
                visual_tokens_lower=0, visual_tokens_upper=0,
                supervised_targets_lower=0, supervised_targets_upper=0,
                potentially_truncated_samples=0)


def accumulate(a, counts, untruncated_length):
    a['samples'] += 1
    a['total_tokens_lower'] += min(x[0] for x in counts)
    a['total_tokens_upper'] += max(x[0] for x in counts)
    a['text_tokens_lower'] += min(x[1] for x in counts)
    a['text_tokens_upper'] += max(x[1] for x in counts)
    a['visual_tokens_lower'] += min(x[2] for x in counts)
    a['visual_tokens_upper'] += max(x[2] for x in counts)
    a['supervised_targets_lower'] += min(x[3] for x in counts)
    a['supervised_targets_upper'] += max(x[3] for x in counts)
    a['potentially_truncated_samples'] += untruncated_length > 8192


if __name__ == '__main__':
    torch.set_num_threads(1)
    conversation_lib.default_conversation = conversation_lib.conv_templates['qwen_2']
    tokenizer = AutoTokenizer.from_pretrained(ROOT / 'ckpt/StreamForest-Qwen2-7B_Siglip',
                                            local_files_only=True, model_max_length=8192)
    tokenizer.add_tokens(['<image>'], special_tokens=True)
    image_id = tokenizer.convert_tokens_to_ids('<image>')
    unmask = {198, *tokenizer.additional_special_tokens_ids[:2]}
    prepare = functions(ROOT / 'llava/train/train.py', ['preprocess_multimodal', 'preprocess_qwen'])
    sampler = functions(ROOT / 'llava/video_utils.py', ['get_frame_indices'])['get_frame_indices']
    metadata = {}
    for name in ['sources.jsonl', 'results.jsonl']:
        for line in (DATA / 'validation_reports/run_20261113_reaudit_resumed' / name).open():
            row = json.loads(line)
            n, fps = row.get('header_frames', row.get('frames')), row.get('fps')
            if n and fps:
                metadata[row['path']] = (n, fps)
    annotations = read(DATA / 'instruction/merge_instruction_train_final.json')
    pg = read(ROOT / 'precomputed/pg_scores_hivau_train_ckpt6500.json')
    omitted = set(read(ROOT / 'logs/stage2_frame_reconstruction_20261127.json')
                  ['reaudit_sampler_replay']['omitted_indices'])
    args = SimpleNamespace(is_multimodal=True, mm_use_im_start_end=False)
    video_info = {}
    for path in sorted({row['video'] for row in annotations}):
        n, fps = metadata[path]
        indices = sampler(64, n, sample='dynamic_fps1', input_fps=fps,
                          min_num_frames=4, max_num_frames=64, local_num_frames=1)
        sec = [str(round(i / fps, 1)) for i in indices]
        msg = (f'\nThe video contains {len(sec)} frames sampled from the past '
               f'{float(sec[-1])-float(sec[0]):.1f} seconds ago ({float(sec[0]):.1f}s '
               f'of the entire video) up to the present moment ({float(sec[-1]):.1f}s '
               'of the entire video). ')
        entry = pg[path]
        scores = [entry['pg_scores'][min(i // entry['sample_interval'] // 4,
                                       len(entry['pg_scores']) - 1)] for i in indices]
        pool = min(8, sum(score >= .6 for score in scores))
        video_info[path] = (msg, memory_bounds(len(indices), pool), len(indices))
    print('Loaded complete metadata and reconstructed frame/pool counts.', flush=True)

    def segment(role, content):
        return f'<|im_start|>{role}\n{content}<|im_end|>\n'

    system_ids = tokenizer.encode(segment('system', 'You are a helpful assistant.'), add_special_tokens=False)
    stage2 = accumulator()
    max_text = 0
    comparisons = 0
    for offset in range(0, len(annotations), 512):
        batch = [(i, annotations[i]) for i in range(offset, min(offset+512, len(annotations))) if i not in omitted]
        prepared = []
        for index, row in batch:
            assert len(row['conversations']) == 2
            msg, bounds, frames = video_info[row['video']]
            source = prepare['preprocess_multimodal']([row['conversations']], args, msg=msg)[0]
            assert source[0]['from'] == 'human' and source[1]['from'] == 'gpt'
            prepared.append((source, bounds))
        users = tokenizer([segment('user', source[0]['value']) for source, _ in prepared],
                          add_special_tokens=False, truncation=False)['input_ids']
        answers = tokenizer([segment('assistant', source[1]['value']) for source, _ in prepared],
                            add_special_tokens=False, truncation=False)['input_ids']
        for (index, row), (source, bounds), user, answer in zip(batch, prepared, users, answers):
            ids = system_ids + user + answer
            labels = [(x if x in unmask else -100) for x in system_ids+user] + answer
            if comparisons < 12:
                reference = prepare['preprocess_qwen']([copy.deepcopy(source)], tokenizer, has_image=True)
                mapped = [-200 if x == image_id else x for x in ids]
                assert reference['input_ids'][0].tolist() == mapped
                assert reference['labels'][0].tolist() == labels
                comparisons += 1
            counts = retained_counts(ids, labels, *bounds)
            accumulate(stage2, counts, len(ids)-1+bounds[1])
            max_text = max(max_text, len(ids)-1)
        if offset % 20480 == 0:
            print('Stage2 samples counted:', stage2['samples'], flush=True)
    assert stage2['samples'] == 97152

    # Eval prompt text and Pool contents can be replayed from full saved PG scores.
    summary = read(EVAL / 'summary.json')
    videos = read(EVAL / 'video_results.json')
    mm = functions(ROOT / 'llava/mm_utils.py', ['tokenizer_image_token'])['tokenizer_image_token']
    eval_helpers = functions(ROOT / 'eval_utils/vad/eval_reactvau_detection.py', ['_generate_time_msg'])
    pool_helper = functions(ROOT / 'llava/model/multimodal_projector/memory_manager.py', ['get_anomaly_context'])['get_anomaly_context']
    stage_eval = accumulator()
    rt_frames, theoretical_sampled = 0, 0
    for video in videos.values():
        fps, n = video['fps'], video['n_frames']
        interval = max(1, int(fps/summary['target_fps']))
        sampled = (n+interval-1)//interval
        assert (sampled+3)//4 == video['num_queries']
        theoretical_sampled += sampled
        pool = []
        expected_triggers = {x['query_idx'] for x in video['trigger_details'] if x['triggered']}
        reconstructed_triggers = 0
        for q, score in enumerate(video['paligemma_scores']):
            group = min(4, sampled-q*4)
            triggered = score >= summary['anomaly_threshold']
            # The JSON intentionally retains only the first ten trigger details.
            if q in expected_triggers:
                assert triggered
            if triggered:
                reconstructed_triggers += 1
                ctx = pool_helper(SimpleNamespace(anomaly_pool_scores=pool))['context_str']
                question = summary['sf_prompt_template'].format(score_pct=int(round(score*100)), anomaly_context=ctx)
                current_time = ((q*4+group-1)*interval)/fps
                msg = eval_helpers['_generate_time_msg'](SimpleNamespace(time_msg_style='short_online_v2'), current_time, q+1)
                conv = conversation_lib.conv_templates['qwen_2'].copy()
                conv.append_message(conv.roles[0], '<image>\n'+msg+question)
                conv.append_message(conv.roles[1], None)
                ids = mm(conv.get_prompt(), tokenizer)
                ids = [image_id if i == -200 else i for i in ids]
                bounds = memory_bounds(q+1, len(pool), replacement_tokens=group*729)
                accumulate(stage_eval, retained_counts(ids, [-100]*len(ids), *bounds), len(ids)-1+bounds[1])
                rt_frames += group
            if score >= summary['pool_threshold']:
                pool.append(score)
                if len(pool) > 8:
                    del pool[pool.index(min(pool))]
        assert reconstructed_triggers == video['trigger_count']
    assert theoretical_sampled == summary['total_segments']
    assert stage_eval['samples'] == summary['total_triggers']

    # Recover PG batch-tail padding using output insertion order, then worker shard.
    items = list(pg.items())
    all_paths = sorted(pg)
    padded_queries, effective_queries, flushes = 0, 0, 0
    for segment_items, assigned in [(items[:70500], all_paths),
                                    (items[70500:], sorted(k for k, _ in items[70500:]))]:
        worker_for = {path: i % 2 for i, path in enumerate(assigned)}
        for worker in range(2):
            buffer = 0
            for path, entry in segment_items:
                if worker_for[path] != worker:
                    continue
                buffer += entry['num_queries']
                effective_queries += entry['num_queries']
                if buffer >= 32:
                    padded_queries += ((buffer+31)//32)*32
                    flushes += 1
                    buffer = 0
            if buffer:
                padded_queries += ((buffer+31)//32)*32
                flushes += 1
    assert effective_queries == 2079326
    stage1_train, stage1_val = 235840*762, 29*12701*760
    fixed = stage1_train + stage1_val + effective_queries*760 + summary['total_queries']*760
    lower = fixed + stage2['total_tokens_lower'] + stage_eval['total_tokens_lower']
    upper = fixed + stage2['total_tokens_upper'] + stage_eval['total_tokens_upper']
    report = {
        'definition': 'Logical LLM sequence positions: visual embeddings plus text including teacher-forced answers; one count per sample/query forward. Supervised targets are a subset. Not API billing tokens or FLOPs.',
        'scope': 'Main production Stage1 training and 29 validations, completed PG precompute results, Stage2 epoch and final successful full eval. CPU grid construction has no LLM tokens. Excludes smoke tests, failed/repeated evals and unsaved PG work.',
        'stage1_training_effective_tokens': stage1_train,
        'stage1_periodic_validation_effective_tokens': stage1_val,
        'pg_precompute_effective_tokens': effective_queries*760,
        'eval_pg_effective_tokens': summary['total_queries']*760,
        'stage2': stage2, 'eval_streamforest': stage_eval,
        'complete_main_pipeline_effective_token_bounds': [lower, upper],
        'reconstructed_sequence_padding': {
            'stage1_train_padded_sequence_length': 825,
            'stage1_train_padding_tokens': 235840*(825-762),
            'stage1_periodic_validation_sampler_duplicate_tokens': 29*3*760,
            'pg_precompute_padded_query_slots': padded_queries,
            'pg_precompute_effective_query_slots': effective_queries,
            'pg_precompute_duplicate_query_slots': padded_queries-effective_queries,
            'pg_precompute_padding_tokens': (padded_queries-effective_queries)*760,
            'pg_precompute_reconstructed_flushes': flushes,
            'pg_padding_assumption': 'Final JSON insertion order preserves per-worker video processing order and buffer flush boundaries across the two known resume segments; unpersisted work excluded.'},
        'verification': {'stage2_preprocessor_reference_comparisons': comparisons,
                         'stage2_max_text_tokens': max_text,
                         'eval_reconstructed_sampled_frames': theoretical_sampled,
                         'eval_triggers': stage_eval['samples'],
                         'eval_rt_encoded_frame_presentations': rt_frames},
        'uncertainty': 'Exact SFTW event split positions and PEMF merging choices depend on unsaved visual-feature similarities. Bounds above are conservative and apply the model 8192-token cap per sequence. Exact historical physical token work additionally requires lost/retried work and recomputation counts.',
        'generated_answer_tokens_in_final_eval': 0,
        'generated_answer_note': 'Final eval uses binary next-token logits; no autoregressive answer generation. Stage2 answers are teacher-forced input positions, already included.',
    }
    padding = sum(report['reconstructed_sequence_padding'][k] for k in
                  ['stage1_train_padding_tokens', 'stage1_periodic_validation_sampler_duplicate_tokens', 'pg_precompute_padding_tokens'])
    report['main_pipeline_sequence_slot_bounds_including_reconstructed_padding'] = [lower+padding, upper+padding]
    out = ROOT / 'logs/pipeline_token_reconstruction_20261127.json'
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
