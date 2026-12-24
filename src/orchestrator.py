import glob
import json
import os
import re
from datetime import datetime, timezone

from src.history_db import HistoryDB

DEFAULT_CONFIG_PATH = 'config/pipeline.json'


def load_pipeline_config(config_path=DEFAULT_CONFIG_PATH):
    defaults = {
        'daily_target': 1,
        'buffer_target': 2,
        'max_retries_per_slot': 3,
        'track_rotation': ['daily_hot', 'recent_5y', 'classic_impact'],
        'schedule_hours': ['09:00'],
        'voice': 'am_michael',
        'speed': 1.22,
        'bgm': 'auto',
        'enable_sfx': True,
        'strict_factcheck': False,
        'ready_queue_dir': 'output/ready_queue',
        'published_dir': 'output/published',
        'required_mount': '',
    }
    if os.path.exists(config_path):
        with open(config_path, 'r', encoding='utf-8') as f:
            user_cfg = json.load(f)
        defaults.update(user_cfg)
    return defaults


def is_storage_ready(required_mount):
    """Verifica se o volume externo configurado está montado e acessível."""
    if not required_mount:
        return True
    return os.path.isdir(required_mount) and os.access(required_mount, os.W_OK)


def count_ready_buffer(ready_queue_dir):
    if not os.path.isdir(ready_queue_dir):
        return 0
    return len(glob.glob(os.path.join(ready_queue_dir, '*.mp4')))


def _slugify(text, max_len=48):
    slug = re.sub(r'[^a-z0-9]+', '-', (text or 'paper').lower()).strip('-')
    return (slug[:max_len].rstrip('-')) or 'paper'


def _build_queue_video_path(manifest, ready_queue_dir):
    os.makedirs(ready_queue_dir, exist_ok=True)
    arxiv_id = re.sub(r'[^a-zA-Z0-9._-]+', '_', str(manifest.get('arxiv_id') or 'arxiv'))
    slug = _slugify(manifest.get('title', 'paper'))
    return os.path.join(ready_queue_dir, f'{arxiv_id}_{slug}.mp4')


def _default_generate_one(track, config, db):
    """Executa o pipeline completo para 1 paper da trilha e salva na pasta ready_queue."""
    from src.fetch_paper import fetch_curated_paper
    from src.generate_script import generate_script
    from src.fact_check import audit_and_fix_storyboard
    from src.build_video import build_final_video

    manifest = fetch_curated_paper(track=track, db=db)
    try:
        generate_script()
        audit_and_fix_storyboard(strict=bool(config.get('strict_factcheck', False)))
        target_mp4 = _build_queue_video_path(manifest, config['ready_queue_dir'])
        out_mp4 = build_final_video(
            final_video=target_mp4,
            voice=config.get('voice', 'am_michael'),
            speed=float(config.get('speed', 1.22)),
            bgm=config.get('bgm', 'auto'),
            enable_sfx=bool(config.get('enable_sfx', True)),
            cleanup=True,
        )
        return {'manifest': manifest, 'output_video': out_mp4}
    except Exception as err:
        db.update_status(
            arxiv_id=manifest.get('arxiv_id'),
            title=manifest.get('title'),
            status='failed',
            error_message=str(err)[:500],
        )
        raise


def run_generation_slot(
    track='auto',
    config=None,
    db=None,
    dry_run=False,
    generator_fn=None,
):
    """Tenta gerar 1 vídeo com retry automático trocando de candidato em caso de falha."""
    cfg = config or load_pipeline_config()
    history = db or HistoryDB()
    rotation = tuple(cfg.get('track_rotation') or ('daily_hot', 'recent_5y', 'classic_impact'))
    chosen_track = history.get_next_track(rotation=rotation) if track == 'auto' else track
    max_retries = max(1, int(cfg.get('max_retries_per_slot', 3)))
    gen_fn = generator_fn or _default_generate_one

    if dry_run:
        from src.curator import select_next_paper
        cand = select_next_paper(track=chosen_track, db=history)
        return {'status': 'dry_run', 'track': chosen_track, 'candidate': cand}

    errors = []
    for attempt in range(1, max_retries + 1):
        print(f'\n--- Slot [{chosen_track}] | Tentativa {attempt}/{max_retries} ---')
        try:
            result = gen_fn(chosen_track, cfg, history)
            return {
                'status': 'success',
                'track': chosen_track,
                'attempts': attempt,
                **result,
            }
        except Exception as err:
            errors.append(str(err))
            print(f'Tentativa {attempt}/{max_retries} falhou na trilha [{chosen_track}]: {err}')

    return {
        'status': 'failed',
        'track': chosen_track,
        'attempts': max_retries,
        'errors': errors,
    }


def fill_buffer(
    config=None,
    db=None,
    max_to_generate=None,
    dry_run=False,
    generator_fn=None,
):
    """Garante que output/ready_queue/ mantenha `buffer_target` vídeos prontos."""
    cfg = config or load_pipeline_config()
    history = db or HistoryDB()

    if not is_storage_ready(cfg.get('required_mount')):
        raise RuntimeError(
            f"Armazenamento externo não montado ou sem permissão de escrita: {cfg.get('required_mount')}"
        )

    ready_dir = cfg.get('ready_queue_dir', 'output/ready_queue')
    os.makedirs(ready_dir, exist_ok=True)
    os.makedirs(cfg.get('published_dir', 'output/published'), exist_ok=True)

    current_ready = count_ready_buffer(ready_dir)
    buffer_target = max(1, int(cfg.get('buffer_target', 2)))
    needed = max(0, buffer_target - current_ready)

    if max_to_generate is not None:
        needed = min(needed, max(0, int(max_to_generate)))

    print(
        f"[{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}] "
        f"Buffer status: {current_ready}/{buffer_target} prontos | a gerar agora: {needed}"
    )

    if needed == 0:
        return {
            'ready_before': current_ready,
            'ready_after': current_ready,
            'buffer_target': buffer_target,
            'generated': [],
            'failed_slots': [],
        }

    generated = []
    failed_slots = []
    for _ in range(needed):
        res = run_generation_slot(
            track='auto',
            config=cfg,
            db=history,
            dry_run=dry_run,
            generator_fn=generator_fn,
        )
        if res['status'] in ('success', 'dry_run'):
            generated.append(res)
        else:
            failed_slots.append(res)

    ready_after = count_ready_buffer(ready_dir)
    return {
        'ready_before': current_ready,
        'ready_after': ready_after,
        'buffer_target': buffer_target,
        'generated': generated,
        'failed_slots': failed_slots,
    }


def print_buffer_status(config_path=DEFAULT_CONFIG_PATH, db=None):
    cfg = load_pipeline_config(config_path)
    history = db or HistoryDB()
    ready_dir = cfg.get('ready_queue_dir', 'output/ready_queue')
    ready_files = sorted(glob.glob(os.path.join(ready_dir, '*.mp4')))
    counts = history.get_status_counts()
    next_track = history.get_next_track(tuple(cfg.get('track_rotation') or ()))

    print('=== Pipeline & Buffer Status ===')
    print(f"Daily target:   {cfg['daily_target']} vídeo(s)/dia | Horários: {', '.join(cfg['schedule_hours'])}")
    print(f"Buffer target:  {len(ready_files)}/{cfg['buffer_target']} vídeos prontos em {ready_dir}/")
    print(f"Próxima trilha: {next_track}")
    print(f"SQLite counts:  {counts}")
    if ready_files:
        print('Vídeos no buffer:')
        for f in ready_files:
            print(f'  - {os.path.basename(f)}')
