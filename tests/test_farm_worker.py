"""Ripe sequence claims, collapsed owner delivery and competing workers."""
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from threading import Barrier

import pytest
from sqlalchemy import update

from tests.test_farm_economy import farm, set_xp
from tests.test_farm_plots import ripe
from Backend.Controller import farm_db as db, farm_worker as worker


@pytest.fixture
def transport(farm, monkeypatch):
    sent, pushed = [], []
    monkeypatch.setattr(worker, '_sent_today', {})
    monkeypatch.setattr(worker, 'today_key', lambda: farm[1]['day'])
    monkeypatch.setattr(worker.socketio, 'emit', lambda event, payload, **kw: sent.append((event, payload, kw)))
    monkeypatch.setattr(worker, '_schedule_push', lambda owner, payload, **kw: pushed.append((owner, payload, kw)))
    monkeypatch.setattr(worker.online_registry, 'is_online', lambda owner: False)
    return sent, pushed


def test_pending_ripe_exact_boundary_and_seq_claim_idempotence(farm):
    db.plant('a', 0, 'carrot')
    db.get_me('b')  # empty plots never selected
    clock = farm[1]
    assert db.pending_ripe(clock['now']) == []
    clock['now'] += timedelta(hours=1)
    due = db.pending_ripe(clock['now'])
    assert due == [{'owner': 'a', 'slot': 0, 'crop_seq': 1}]
    assert db.mark_ripe_notified('a', due, clock['now']) == [0]
    assert db.mark_ripe_notified('a', due, clock['now']) == []
    assert db.pending_ripe(clock['now']) == []
    with db.Session() as s:
        assert s.get(db.FarmPlot, ('a', 0)).notified_ready_seq == 1
    db.harvest('a', 0)
    ripe(clock)
    assert db.pending_ripe(clock['now']) == [{'owner': 'a', 'slot': 0, 'crop_seq': 2}]
    assert db.mark_ripe_notified('a', due, clock['now']) == []  # stale snapshot cannot mark new planting


def test_stale_pending_after_harvest_or_replant_does_not_emit(farm, transport, monkeypatch):
    ripe(farm[1], slots=(0, 1))
    due = db.pending_ripe(farm[1]['now'])
    db.harvest('a', 0)
    db.harvest('a', 1)
    db.plant('a', 1, 'carrot')
    monkeypatch.setattr(db, 'pending_ripe', lambda now: due)
    worker._run_once()
    assert transport == ([], []) and worker._sent_today == {}


def test_group_per_owner_one_socket_and_offline_push_mark_before_send(farm, transport, monkeypatch):
    ripe(farm[1], slots=(0, 1, 2))
    ripe(farm[1], owner='b', slots=(0,))
    sent, pushed = transport
    original_emit = worker.socketio.emit

    def emit(event, payload, **kw):
        assert db.pending_ripe(farm[1]['now']) == [] if kw['room'] == 'user_b' else all(
            p['owner'] != 'a' for p in db.pending_ripe(farm[1]['now']))
        original_emit(event, payload, **kw)
    monkeypatch.setattr(worker.socketio, 'emit', emit)
    worker._run_once()
    assert sorted(sent, key=lambda x: x[2]['room']) == [
        ('farm_ripe', {'count': 3, 'slots': [0, 1, 2], 'day': '2026-12-19'}, {'room': 'user_a'}),
        ('farm_ripe', {'count': 1, 'slots': [0], 'day': '2026-12-19'}, {'room': 'user_b'})]
    assert len(pushed) == 2
    assert pushed[0][1]['url'] == '/farm' and pushed[0][1]['tag'] == 'farm-ripe-2026-12-19'
    assert pushed[0][2] == {'sender': None}
    worker._run_once()
    worker._sent_today.clear()  # restart/another process cannot repeat these sequences
    worker._run_once()
    assert len(sent) == len(pushed) == 2


def test_daily_owner_collapse_marks_suppressed_sequences_and_next_day_sends(farm, transport):
    clock = farm[1]
    ripe(clock)
    worker._run_once()
    db.harvest('a', 0)
    ripe(clock)
    worker._run_once()
    assert db.pending_ripe(clock['now']) == []
    assert len(transport[0]) == len(transport[1]) == 1
    clock['day'] = '2026-12-20'
    clock['now'] += timedelta(hours=24)
    db.harvest('a', 0)
    ripe(clock)
    worker._run_once()
    assert len(transport[0]) == len(transport[1]) == 2
    assert transport[0][-1][1]['day'] == '2026-12-20'


def test_online_only_socket_offline_push(farm, transport, monkeypatch):
    ripe(farm[1])
    ripe(farm[1], owner='b')
    monkeypatch.setattr(worker.online_registry, 'is_online', lambda owner: owner == 'a')
    worker._run_once()
    assert len(transport[0]) == 2
    assert [p[0] for p in transport[1]] == ['b']


def test_durian_waits_for_next_fruit_not_initial_ready_and_rearms_each_cycle(farm, transport):
    clock = farm[1]
    set_xp('a', 30000)
    db.plant('a', 13, 'durian')
    assert not db.pending_ripe(clock['now'])
    clock['now'] += timedelta(hours=48)
    worker._run_once()
    assert len(transport[0]) == 1
    db.harvest('a', 13)
    assert not db.pending_ripe(clock['now'])  # ready_at already past, next_fruit_at tomorrow
    clock['now'] += timedelta(hours=24)
    clock['day'] = '2026-12-22'
    due = db.pending_ripe(clock['now'])
    assert due == [{'owner': 'a', 'slot': 13, 'crop_seq': 2}]
    worker._run_once()
    assert len(transport[0]) == 2 and not db.pending_ripe(clock['now'])


def test_multiple_workers_claim_whole_batch_once(farm, transport, monkeypatch):
    ripe(farm[1], slots=(0, 1, 2))
    original_pending = db.pending_ripe
    barrier = Barrier(2)

    def pending(now):
        plots = original_pending(now)
        barrier.wait(timeout=10)
        return plots
    monkeypatch.setattr(db, 'pending_ripe', pending)
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(lambda _: worker._run_once(), range(2)))
    assert len(transport[0]) == len(transport[1]) == 1
    assert transport[0][0][1]['slots'] == [0, 1, 2]
    with db.Session() as s:
        assert all(s.get(db.FarmPlot, ('a', slot)).notified_ready_seq == 1 for slot in (0, 1, 2))


@pytest.mark.parametrize('failed_transport', ['socket', 'push'])
def test_transport_failure_does_not_rollback_marks_or_block_other_owners(farm, transport, monkeypatch, failed_transport):
    ripe(farm[1])
    ripe(farm[1], owner='b')

    def fail(*args, **kwargs):
        raise RuntimeError('transport down')
    if failed_transport == 'socket':
        monkeypatch.setattr(worker.socketio, 'emit', fail)
    else:
        monkeypatch.setattr(worker, '_schedule_push', fail)
    worker._run_once()
    assert not db.pending_ripe(farm[1]['now'])
    assert worker._sent_today == {'a': '2026-12-19', 'b': '2026-12-19'}
    assert len(transport[1] if failed_transport == 'socket' else transport[0]) == 2


def test_worker_query_failure_is_caught_and_daily_cache_pruned(farm, transport, monkeypatch, caplog):
    worker._sent_today['old'] = '2026-12-18'

    def fail(now):
        raise RuntimeError('db busy')
    monkeypatch.setattr(db, 'pending_ripe', fail)
    worker._run_once()
    assert worker._sent_today == {} and 'db busy' in caplog.text


def test_start_once_socketio_interval_and_startup_retry(monkeypatch):
    monkeypatch.setattr(worker, '_started', False)
    tasks, runs, sleeps = [], [], []
    monkeypatch.setattr(worker.socketio, 'start_background_task', tasks.append)
    monkeypatch.setattr(worker, '_run_once', lambda: runs.append(True))
    worker.start_farm_worker()
    worker.start_farm_worker()
    assert len(tasks) == 1

    def sleep(seconds):
        sleeps.append(seconds)
        raise StopIteration
    monkeypatch.setattr(worker.socketio, 'sleep', sleep)
    with pytest.raises(StopIteration):
        tasks[0]()
    assert runs == [True] and sleeps == [60]
    monkeypatch.setattr(worker, '_started', False)

    def fail(task):
        raise RuntimeError('not initialized')
    monkeypatch.setattr(worker.socketio, 'start_background_task', fail)
    worker.start_farm_worker()
    assert not worker._started


def test_competing_claims_do_not_depend_on_shared_daily_cache(farm):
    ripe(farm[1], slots=(0, 1, 2))
    now = farm[1]['now']
    due = db.pending_ripe(now)
    barrier = Barrier(2)

    def claim():
        barrier.wait(timeout=10)
        return db.mark_ripe_notified('a', due, now)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: claim(), range(2)))
    assert sorted(results) == [[], [0, 1, 2]]
