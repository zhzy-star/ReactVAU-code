"""Reconstruct token counts and throughput from the saved single-frame VAD run.

No model weights are loaded and no GPU inference is run. Dynamic memory lengths
are conservative bounds, not measurements. Vision-encoder outputs and LLM input
positions are separate accounting layers and must not be added together.
"""
import csv
import json
import runpy
from pathlib import Path
from types import SimpleNamespace

import torch
from PIL import Image
from transformers import AutoProcessor, AutoTokenizer
from llava import conversation as conversation_lib

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'eval_results/single_frame_pipeline/20261204_185300_150269'
EVAL = next((RUN / 'full/ucf-crime').glob('*/summary.json')).parent


def main():
    torch.set_num_threads(1)
    helpers = runpy.run_path(str(ROOT / 'logs/reconstruct_pipeline_tokens_20261127.py'))
    functions, memory_bounds = helpers['functions'], helpers['memory_bounds']
    summary = json.loads((EVAL / 'summary.json').read_text())
    videos = json.loads((EVAL / 'video_results.json').read_text())
    tokenizer = AutoTokenizer.from_pretrained(summary['streamforest_model_base'], local_files_only=True)
    tokenize_image = functions(ROOT / 'llava/mm_utils.py', ['tokenizer_image_token'])['tokenizer_image_token']
    time_msg = functions(ROOT / 'eval_utils/vad/eval_reactvau_detection_single_frame.py', ['_generate_time_msg'])['_generate_time_msg']
    context = functions(ROOT / 'llava/model/multimodal_projector/memory_manager.py', ['get_anomaly_context'])['get_anomaly_context']
    processor = AutoProcessor.from_pretrained(summary['paligemma_model_path'], local_files_only=True)
    processor.image_processor.size = {'height': 384, 'width': 384}
    processor.image_seq_length = 729
    processor.image_processor.image_seq_length = 729
    inputs = processor(text='<image>'+summary['paligemma_prompt'], images=Image.new('RGB', (384, 384)), return_tensors='pt')
    pg_len = int(inputs['attention_mask'].sum())
    pg_visual = int((inputs['input_ids'] == processor.tokenizer.convert_tokens_to_ids('<image>')).sum())
    assert pg_visual == 729
    counts = dict(triggers=0, sampled_frames=0, queries=0, rt_frames=0, pool_updates=0,
                  sf_text=0, sf_visual_lower=0, sf_visual_upper=0,
                  sf_total_lower=0, sf_total_upper=0, pool_visual=0, memory_without_rt_lower=0,
                  memory_without_rt_upper=0, potentially_truncated_queries=0)
    per_video = []
    for key, v in videos.items():
        fps, n = v['fps'], v['n_frames']
        interval = max(1, int(fps / summary['target_fps']))
        sampled = (n + interval - 1) // interval
        assert (sampled + 3) // 4 == v['num_queries']
        counts['sampled_frames'] += sampled
        counts['queries'] += v['num_queries']
        pool = []
        triggered_count = 0
        for q, score in enumerate(v['paligemma_scores']):
            group = min(4, sampled - 4*q)
            if score >= summary['anomaly_threshold']:
                triggered_count += 1
                counts['triggers'] += 1
                ctx = context(SimpleNamespace(anomaly_pool_scores=pool))['context_str']
                question = summary['sf_prompt_template'].format(score_pct=int(round(score * 100)), anomaly_context=ctx)
                current_time = (q*4 + group - 1)*interval/fps
                msg = time_msg(SimpleNamespace(time_msg_style='short_online_v2'), current_time, q+1)
                conv = conversation_lib.conv_templates['qwen_2'].copy()
                conv.append_message(conv.roles[0], '<image>\n'+msg+question)
                conv.append_message(conv.roles[1], None)
                ids = tokenize_image(conv.get_prompt(), tokenizer)
                assert ids.count(-200) == 1
                text = len(ids) - 1
                low, high = memory_bounds(q+1, len(pool), replacement_tokens=group*729)
                counts['sf_text'] += text
                counts['sf_visual_lower'] += low
                counts['sf_visual_upper'] += high
                counts['sf_total_lower'] += min(8192, low + text)
                counts['sf_total_upper'] += min(8192, high + text)
                counts['potentially_truncated_queries'] += high + text > 8192
                counts['pool_visual'] += len(pool)*128
                counts['memory_without_rt_lower'] += low - group*729 - len(pool)*128
                counts['memory_without_rt_upper'] += high - group*729 - len(pool)*128
                counts['rt_frames'] += group
            if score >= summary['pool_threshold']:
                counts['pool_updates'] += 1
                pool.append(score)
                if len(pool) > 8:
                    del pool[pool.index(min(pool))]
        assert triggered_count == v['trigger_count']
        per_video.append(dict(video=key, original_frames=n, sampled_frames=sampled,
                              queries=v['num_queries'], triggers=triggered_count))
    assert counts['triggers'] == summary['total_triggers']
    assert counts['queries'] == summary['total_queries']
    assert counts['sampled_frames'] == summary['total_segments']
    assert sum(v['n_frames'] for v in videos.values()) == summary['total_frames']
    assert counts['potentially_truncated_queries'] == 0
    q, tr = counts['queries'], counts['triggers']
    timing = summary['timing']
    busy = sum(r['elapsed_time_sec'] for r in summary['rank_stats'])
    wall = summary['elapsed_time_sec']
    stage_times = {
        'fast_pg': timing['pg_total_sec'],
        'memory_update': q*timing['memory_avg_per_query_ms']/1000,
        'rt_anomaly_encode': tr*timing['rt_anomaly_encode_avg_ms']/1000,
        'sf_llm_inference': tr*timing['sf_inference_avg_ms']/1000,
        'anomaly_pool_update': counts['pool_updates']*timing['anomaly_pool_update_avg_ms']/1000,
        'sf_trigger_inclusive': tr*timing['sf_trigger_avg_ms']/1000,
    }
    stage_times['unseparated_processing'] = busy - stage_times['fast_pg'] - stage_times['memory_update'] - stage_times['sf_trigger_inclusive']
    stages = [
        dict(part='fast_pg', events=q, frame_presentations=q, visual_tokens=q*729,
             llm_tokens=q*pg_len, seconds=stage_times['fast_pg']),
        dict(part='sf_base_vision_encode', events=q, frame_presentations=q,
             visual_tokens=q*729, llm_tokens=0, seconds=None),
        dict(part='memory_update', events=q, frame_presentations=q,
             visual_input_tokens=q*729, llm_tokens=0, seconds=stage_times['memory_update']),
        dict(part='rt_anomaly_encode', events=tr, frame_presentations=counts['rt_frames'],
             visual_tokens=counts['rt_frames']*729, llm_tokens=0, seconds=stage_times['rt_anomaly_encode']),
        dict(part='sf_llm_inference', events=tr, frame_presentations=counts['rt_frames'],
             llm_tokens_lower=counts['sf_total_lower'], llm_tokens_upper=counts['sf_total_upper'],
             seconds=stage_times['sf_llm_inference']),
        dict(part='anomaly_pool_update', events=counts['pool_updates'],
             compressed_tokens_created=counts['pool_updates']*128, llm_tokens=0,
             seconds=stage_times['anomaly_pool_update']),
    ]
    for stage in stages:
        seconds = stage['seconds']
        stage['timing_status'] = 'unrecorded' if seconds is None else ('logged_total' if stage['part'] == 'fast_pg' else 'estimated_from_rounded_mean')
        stage['events_per_second_over_summed_component_time'] = stage['events']/seconds if seconds else None
        stage['frames_per_second_over_summed_component_time'] = stage.get('frame_presentations', 0)/seconds if seconds and 'frame_presentations' in stage else None
    ranks = []
    for rank in summary['rank_stats']:
        selected = [v for v in per_video if v['video'] in rank['assigned_video_keys']]
        seconds = rank['elapsed_time_sec']
        ranks.append(dict(rank=rank['rank'], seconds=seconds,
                          original_fps=sum(v['original_frames'] for v in selected)/seconds,
                          sampled_fps=sum(v['sampled_frames'] for v in selected)/seconds,
                          query_hz=sum(v['queries'] for v in selected)/seconds))
    fast_tokens = q*pg_len
    result = {
        'scope': 'Only the successful 290-video single-frame UCF-Crime VAD evaluation; offline training and HIVAU text generation are excluded.',
        'sources': {'summary': str(EVAL/'summary.json'), 'videos': str(EVAL/'video_results.json')},
        'definitions': {
            'llm_tokens': 'Logical nonpadding LLM input positions including visual embeddings and text. No autoregressive generation in this binary-logit evaluation.',
            'encoder_tokens': 'Vision patch outputs, accounted separately from LLM input positions; do not add encoder and LLM tokens.',
            'component_fps': 'Component frame presentations divided by summed component timer durations across ranks; not measured standalone single-GPU or aggregate parallel FPS.',
            'wall_fps': 'Dataset frames divided by maximum rank elapsed processing time; four GPUs, includes video reading, base visual encoding and model processing, excludes model loading and final metrics.',
            'bounds': 'Conservative SFTW/PEMF memory bounds from memory_manager.py. Actual split and merge choices depend on unsaved feature similarities.',
            'rounding': 'Component means were saved to 0.1 ms; derived totals are approximate. Timers use time.time without explicit CUDA synchronization.'},
        'counts': counts,
        'pg_per_query': {'visual': pg_visual, 'text_and_special': pg_len-pg_visual, 'total': pg_len},
        'sf_per_trigger_average': {'text': counts['sf_text']/tr,
            'visual_lower': counts['sf_visual_lower']/tr, 'visual_upper': counts['sf_visual_upper']/tr,
            'total_lower': counts['sf_total_lower']/tr, 'total_upper': counts['sf_total_upper']/tr},
        'llm_input_tokens': {'pg_visual': q*729, 'pg_text': q*(pg_len-729), 'pg_total': fast_tokens,
            'sf_visual_lower': counts['sf_visual_lower'], 'sf_visual_upper': counts['sf_visual_upper'],
            'sf_text': counts['sf_text'], 'sf_total_lower': counts['sf_total_lower'], 'sf_total_upper': counts['sf_total_upper'],
            'combined_lower': fast_tokens+counts['sf_total_lower'], 'combined_upper': fast_tokens+counts['sf_total_upper'],
            'generated_answer_tokens': 0},
        'vision_encoder_output_tokens': {'pg': q*729, 'sf_base': q*729,
            'rt_anomaly': counts['rt_frames']*729, 'total': (q*2+counts['rt_frames'])*729},
        'end_to_end': {'gpus': summary['world_size'], 'processing_wall_seconds': wall,
            'logged_startup_to_saved_results_seconds': 9725.913,
            'logged_startup_to_saved_results_original_fps': summary['total_frames']/9725.913,
            'logged_startup_to_saved_results_sampled_fps': counts['sampled_frames']/9725.913,
            'original_frames': summary['total_frames'], 'sampled_frames': counts['sampled_frames'],
            'original_fps': summary['total_frames']/wall, 'sampled_fps': counts['sampled_frames']/wall,
            'query_hz': q/wall, 'trigger_hz': tr/wall,
            'sum_rank_processing_seconds': busy, 'rank_time_utilization_fraction': busy/(4*wall),
            'mean_original_frames_per_rank_processing_second': summary['total_frames']/busy,
            'normal_query_ms': timing['normal_query_avg_ms'],
            'triggered_query_ms': timing['normal_query_avg_ms']+timing['sf_trigger_avg_ms'],
            'weighted_query_ms': timing['normal_query_avg_ms']+tr/q*timing['sf_trigger_avg_ms'],
            'weighted_query_hz_excluding_unseparated_processing': 1000/(timing['normal_query_avg_ms']+tr/q*timing['sf_trigger_avg_ms'])},
        'summed_component_seconds': stage_times, 'stages': stages, 'ranks': ranks,
        'unrecorded_separately': ['Video seek/decode and preprocessing', 'Always-on StreamForest base vision encoding', 'Score expansion/smoothing, ground truth and loop overhead'],
    }
    out = RUN/'single_frame_eval_efficiency.json'
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
    csv_path = RUN/'single_frame_eval_efficiency.csv'
    keys = list(dict.fromkeys(k for stage in stages for k in stage))
    with csv_path.open('w') as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(stages)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
