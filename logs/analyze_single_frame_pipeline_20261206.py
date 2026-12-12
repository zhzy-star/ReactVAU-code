"""Audit the complete single-frame training pipeline without running models.

Reuse the repository's existing token reconstruction implementation with this
run's PG scores. Historical sampler replay is conditional on unchanged dataset,
sampler configuration and the verified equality of all final CPU RNG states.
"""
import csv
import json
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'eval_results/single_frame_pipeline/20261204_185300_150269'
FAST = ROOT / 'ckpt/paligemma2-3b-vad-lora-384-combined-binary_single_frame/20261203_232922_25963/training_20261204_093353_392230'


def read(path):
    return json.loads(Path(path).read_text())


def span(start, end):
    return (datetime.fromisoformat(end)-datetime.fromisoformat(start)).total_seconds()


def main():
    import torch
    from PIL import Image
    from transformers import AutoProcessor

    torch.set_num_threads(1)
    rng_checks = []
    for rank in range(4):
        old = torch.load(ROOT/f'ckpt/hivau-finetune/reactvau-hivau/checkpoint-12144/rng_state_{rank}.pth', map_location='cpu', weights_only=False)
        new = torch.load(ROOT/f'ckpt/hivau-finetune/reactvau_single_frame_20261204_185300_150269/checkpoint-12144/rng_state_{rank}.pth', map_location='cpu', weights_only=False)
        rng_checks.append(torch.equal(old['cpu'], new['cpu']))
    assert all(rng_checks)
    source_path = ROOT/'logs/reconstruct_pipeline_tokens_20261127.py'
    source = source_path.read_text().split('    # Eval prompt text and Pool contents')[0]
    source = source.replace("ROOT / 'precomputed/pg_scores_hivau_train_ckpt6500.json'", "ROOT / 'eval_results/single_frame_pipeline/20261204_185300_150269/pg_scores_hivau_train_single_frame.json'")
    namespace = {'__name__': '__main__', '__file__': str(source_path)}
    exec(compile(source, str(source_path), 'exec'), namespace)
    stage2 = namespace['stage2']
    pg = namespace['pg']
    annotations, metadata, video_info, omitted = (namespace[k] for k in ['annotations', 'metadata', 'video_info', 'omitted'])
    stage2_frames = sum(video_info[row['video']][2] for i, row in enumerate(annotations) if i not in omitted)
    stage2_original = sum(metadata[row['video']][0] for i, row in enumerate(annotations) if i not in omitted)
    old_fps = read(ROOT/'logs/per_stage_fps_20261127.json')['rows']
    assert stage2_frames == old_fps[3]['sampled_frame_presentations']
    assert stage2_original == old_fps[3]['original_source_frames']
    fast_config = read(FAST/'training_config.json')
    processor = AutoProcessor.from_pretrained(fast_config['model_args']['model_name_or_path'], local_files_only=True)
    processor.image_processor.size = {'height':384, 'width':384}
    processor.image_processor.image_seq_length = processor.image_seq_length = 729
    image = Image.new('RGB', (384,384))
    prompt = '<image>'+fast_config['prompt']
    pg_input = processor(text=[prompt], images=[image], return_tensors='pt')
    prefix_len = int(pg_input['attention_mask'].sum())
    train_counts = {}
    for answer in ['Yes', 'No']:
        inp = processor(text=[prompt], images=[image], suffix=[answer+processor.tokenizer.eos_token],
                        return_tensors='pt', padding='max_length', max_length=96, truncation=True)
        suffix_start = int((inp['labels'][0] != -100).nonzero()[0])
        train_counts[answer] = {'effective':int(inp['attention_mask'].sum()), 'padded':int(inp['input_ids'].numel()),
                               'prefix_slots':suffix_start,
                               'effective_prefix':int(inp['attention_mask'][0,:suffix_start].sum())}
    assert train_counts['Yes'] == train_counts['No']
    train_len = train_counts['Yes']['effective']
    validation_len = train_counts['Yes']['effective_prefix']
    metrics = read(FAST/'metrics_summary.json')
    log = (FAST/'training.log').read_text()
    validations = log.count("'eval_runtime':")
    assert validations == len(metrics['eval_history']) == 31
    train_n = 7370*32
    val_n = fast_config['split_info']['val_samples']*validations
    # Dataset generation statistics count all successful outputs before balancing.
    prep_stats = read(ROOT/'vad/vad_data/paligemma_train_single_frame/training_stats.json')
    generated = sum(sum(v['sample_stats'][k] for k in ['positives','hard_negatives','easy_negatives']) for v in prep_stats['per_dataset'].values())
    assert generated == old_fps[0]['grid_count']
    pg_queries = sum(v['num_queries'] for v in pg.values())
    pg_original = sum(v['n_frames'] for v in pg.values())
    pg_sampled = sum((v['n_frames']+v['sample_interval']-1)//v['sample_interval'] for v in pg.values())
    eval_report = read(RUN/'single_frame_eval_efficiency.json')
    durations = [
        span('2026-12-03T23:29:26','2026-12-04T09:33:39'),
        span('2026-12-04T09:33:54.104','2026-12-04T16:46:50.103'),
        span('2026-12-04T18:53:09.196','2026-12-05T11:43:22.577'),
        span('2026-12-05T11:43:36.452','2026-12-06T07:17:20.087795'),
        eval_report['end_to_end']['logged_startup_to_saved_results_seconds'],
    ]
    token_values = [
        (0,0),
        (train_n*train_len + val_n*validation_len,)*2,
        (pg_queries*prefix_len,)*2,
        (stage2['total_tokens_lower'],stage2['total_tokens_upper']),
        (eval_report['llm_input_tokens']['combined_lower'],eval_report['llm_input_tokens']['combined_upper']),
    ]
    names = ['数据准备：抽帧、生成单帧图片','Stage1训练，含周期验证及最终验证','PG预计算','Stage2训练，含初始化和保存','完整eval，含初始化和结果保存']
    originals = [old_fps[0]['original_source_frames'],None,pg_original,stage2_original,eval_report['end_to_end']['original_frames']]
    frames = [generated*4,train_n,pg_sampled,stage2_frames,eval_report['end_to_end']['sampled_frames']]
    model_frames = [generated,train_n,pg_queries,stage2_frames,eval_report['counts']['queries']]
    rows = []
    for name,seconds,original,sampled,model,(lo,hi) in zip(names,durations,originals,frames,model_frames,token_values):
        rounded = round(seconds)
        rows.append(dict(stage=name,seconds=seconds,duration=f'{rounded//3600}小时{rounded%3600//60:02d}分{rounded%60:02d}秒',
            original_source_frame_presentations=original, sampled_frame_presentations=sampled,
            original_frame_fps=original/seconds if original is not None else None,
            sampled_frame_fps=sampled/seconds, single_image_or_frame_presentation_fps=model/seconds,
            llm_input_tokens_lower=lo,llm_input_tokens_upper=hi))
    # Precompute duplicates only pad batch tails. Reconstruct flushes from output
    # insertion order within each of the two round-robin worker assignments.
    worker_for = {path:i%2 for i,path in enumerate(sorted(pg))}
    padded_queries = 0
    for worker in range(2):
        buffer = 0
        for path, entry in pg.items():
            if worker_for[path] != worker:
                continue
            buffer += entry['num_queries']
            if buffer >= 32:
                padded_queries += ((buffer+31)//32)*32
                buffer = 0
        if buffer:
            padded_queries += ((buffer+31)//32)*32
    result = {
        'scope':'Data preparation and Stage1 from run 20261203_232922_25963; PG precompute, Stage2 and final UCF-Crime VAD eval from run 20261204_185300_150269. Excludes standalone fast eval, smoke/debug work, gaps and later HIVAU generation.',
        'rows':rows,
        'stage_time_sum_seconds':sum(durations),
        'logical_llm_input_tokens_total_lower':sum(v[0] for v in token_values),
        'logical_llm_input_tokens_total_upper':sum(v[1] for v in token_values),
        'stage1':{'training_samples':train_n,'validation_passes':validations,'validation_samples_per_pass':fast_config['split_info']['val_samples'],
                  'train_token_lengths':train_counts,'validation_prefix_tokens':validation_len,
                  'train_only_tokens':train_n*train_len,'validation_tokens':val_n*validation_len,
                  'train_and_validation_frame_presentations':train_n+val_n,
                  'train_and_validation_frame_fps':(train_n+val_n)/durations[1],
                  'training_padding_positions':train_n*(train_counts['Yes']['padded']-train_len)},
        'pg':{'queries':pg_queries,'sampled_frames':pg_sampled,'original_frames':pg_original,
              'prefix_tokens':prefix_len,'batch_tail_padded_query_slots':padded_queries,
              'batch_tail_duplicate_query_slots':padded_queries-pg_queries,
              'batch_tail_duplicate_input_tokens':(padded_queries-pg_queries)*prefix_len},
        'stage2':stage2,
        'verification':{'all_four_final_cpu_rng_equal_previous_sampler_replay':rng_checks,
                        'omitted_stage2_indices_conditional_replay':sorted(omitted),
                        'stage2_sampled_frames':stage2_frames,'stage2_original_source_frame_presentations':stage2_original,
                        'preprocessor_reference_comparisons':namespace['comparisons']},
        'notes':[
            'Original-frame FPS is source-video frame coverage, not the count of physically decoded frames. Stage2 repeats source clips for multiple tasks.',
            'Data preparation reads four-frame groups and emits one single-frame image; sampled FPS counts four source-frame slots/output. Output images/s is also provided.',
            'Stage1 FPS uses training input frames only, while duration and token count include all 31 validations (29 periodic, final training step, and best-checkpoint evaluation). Combined train+validation frame FPS is separately provided.',
            'PG sampled FPS counts frames read; one image in each four-frame group enters PG. Both frame rates are provided.',
            'LLM tokens count nonpadding logical input positions including visual embeddings, text and teacher-forced answers; excludes padding, batch duplication, recomputation and backward execution.',
            'Stage2 memory token lengths are conservative bounds. Sample counts rely on prior sampler replay with same data/configuration and matching all four final CPU RNG states; sampler state was not saved.',
        ],
        'sources':{'fast_config':str(FAST/'training_config.json'),'fast_log':str(FAST/'training.log'),
                   'data_preparation_log':str(ROOT/'eval_results/single_frame_pipeline/20261203_232922_25963/01_generate_data.log'),
                   'pg_log':str(RUN/'04_precompute_scores.log'),'stage2_log':str(RUN/'05_train_slow.log'),
                   'eval_efficiency':str(RUN/'single_frame_eval_efficiency.json')},
    }
    (RUN/'single_frame_pipeline_efficiency.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    with (RUN/'single_frame_pipeline_efficiency.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
