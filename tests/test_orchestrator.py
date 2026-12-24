import os
from src.history_db import HistoryDB
from src.orchestrator import (
    count_ready_buffer,
    fill_buffer,
    is_storage_ready,
    load_pipeline_config,
    run_generation_slot,
)


def test_fill_buffer_skips_when_already_full(tmp_path):
    ready_dir = tmp_path / 'ready_queue'
    ready_dir.mkdir()
    (ready_dir / 'a.mp4').write_bytes(b'0')
    (ready_dir / 'b.mp4').write_bytes(b'0')

    cfg = load_pipeline_config(str(tmp_path / 'missing.json'))
    cfg['buffer_target'] = 2
    cfg['ready_queue_dir'] = str(ready_dir)
    cfg['published_dir'] = str(tmp_path / 'published')
    cfg['required_mount'] = ''

    called = {'count': 0}

    def fake_gen(track, config, db):
        called['count'] += 1
        return {'output_video': 'x.mp4'}

    db = HistoryDB(str(tmp_path / 'history.db'))
    res = fill_buffer(config=cfg, db=db, generator_fn=fake_gen)
    assert res['ready_before'] == 2
    assert res['generated'] == []
    assert called['count'] == 0


def test_run_generation_slot_retries_and_succeeds_on_second_candidate(tmp_path):
    ready_dir = tmp_path / 'ready_queue'
    ready_dir.mkdir()
    db = HistoryDB(str(tmp_path / 'history.db'))
    cfg = {
        'max_retries_per_slot': 3,
        'track_rotation': ['daily_hot', 'recent_5y', 'classic_impact'],
        'ready_queue_dir': str(ready_dir),
    }

    attempts = {'n': 0}

    def flaky_gen(track, config, history_db):
        attempts['n'] += 1
        if attempts['n'] == 1:
            history_db.record_paper(title='Broken Paper', arxiv_id='2612.00001', track=track, status='failed')
            raise RuntimeError('PDF corrupted')
        out_path = os.path.join(config['ready_queue_dir'], '2612.00002_ok.mp4')
        with open(out_path, 'wb') as f:
            f.write(b'ok')
        history_db.record_paper(title='Good Paper', arxiv_id='2612.00002', track=track, status='ready')
        return {'output_video': out_path}

    res = run_generation_slot(track='daily_hot', config=cfg, db=db, generator_fn=flaky_gen)
    assert res['status'] == 'success'
    assert res['attempts'] == 2
    assert count_ready_buffer(str(ready_dir)) == 1
    assert db.get_status_counts() == {'failed': 1, 'ready': 1}


def test_run_generation_slot_respects_max_retries_and_storage_check(tmp_path):
    assert is_storage_ready(str(tmp_path))
    assert not is_storage_ready(str(tmp_path / 'nonexistent_mount'))

    db = HistoryDB(str(tmp_path / 'history.db'))
    cfg = {'max_retries_per_slot': 2, 'track_rotation': ['daily_hot']}

    def always_fail(track, config, history_db):
        raise RuntimeError('API down')

    res = run_generation_slot(track='daily_hot', config=cfg, db=db, generator_fn=always_fail)
    assert res['status'] == 'failed'
    assert res['attempts'] == 2
    assert len(res['errors']) == 2
