# Copyright 2025-2026 QUANTUMZ.IO sp. z o.o.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Atomic tests for veloxq_sdk.api.jobs."""

import io
import json
import time
import warnings

import dimod
import h5py
import numpy as np
import pytest
from websockets.datastructures import Headers
from websockets.exceptions import ConnectionClosedError, InvalidStatus
from websockets.frames import Close
from websockets.http11 import Response

from veloxq_sdk.api import jobs as jobs_module
from veloxq_sdk.api.jobs import (
    Job,
    JobCancelledWarning,
    JobLogsRow,
    JobStatus,
    LogCategory,
    PeriodFilter,
    TimePeriod,
    VeloxSampleSet,
)
from veloxq_sdk.api.problems import File


def job_json(job_id: str = 'j1', status: str = 'running', **overrides) -> dict:
    payload = {
        'id': job_id,
        'createdAt': '2026-01-01T00:00:00Z',
        'updatedAt': '2026-01-01T00:00:00Z',
        'status': status,
    }
    payload.update(overrides)
    return payload


def update_json(*, finished: bool, status: str = 'running', **overrides) -> dict:
    payload = {
        'finished': finished,
        'status': status,
        'statusMessage': None,
        'updatedAt': '2026-01-02T03:04:05Z',
        'statistics': {'usage_time': 1.5, 'total_cost': 0.25},
        'timeline': [
            {'name': 'created', 'value': '2026-01-01T00:00:00Z'},
            {'name': 'running', 'value': 0.5},
        ],
    }
    payload.update(overrides)
    return payload


def make_job(status: str = 'running', **overrides) -> Job:
    return Job.model_validate(job_json(status=status, **overrides))


def write_result_h5(
    path, *, states, energies, metadata, labels=None, extra=None, attrs=None,
):
    with h5py.File(path, 'w') as hdf:
        spectrum = hdf.require_group('Spectrum')
        for key, value in (attrs or {}).items():
            spectrum.attrs[key] = value
        spectrum.create_dataset('states', data=np.asarray(states, dtype=np.int8))
        spectrum.create_dataset('energies', data=np.asarray(energies))
        spectrum.create_dataset('metadata', data=json.dumps(metadata))
        if labels is not None:
            spectrum.create_dataset('labels', data=labels)
        for key, value in (extra or {}).items():
            spectrum.create_dataset(key, data=value)


class TestJobModel:
    def test_validates_camel_payload_with_file(self):
        job = make_job(
            file={
                'id': 'f1',
                'name': 'inst.h5',
                'size': 10,
                'uploadedBytes': 10,
                'createdAt': '2026-01-01T00:00:00Z',
                'status': 'completed',
            },
        )
        assert isinstance(job.file, File)
        assert job.file.name == 'inst.h5'

    def test_file_defaults_to_none(self):
        assert make_job().file is None

    def test_result_available_defaults_to_none(self):
        assert make_job().result_available is None
        assert make_job(resultAvailable=True).result_available is True

    def test_status_stored_as_value(self):
        assert make_job(status='completed').status == (
            JobStatus.COMPLETED.value
        )

    def test_logs_row_str(self):
        row = JobLogsRow.model_validate(
            {'category': 'INFO', 'message': 'hello'},
        )
        assert '[LogCategory.INFO] hello' in str(row) or 'INFO' in str(row)


class TestWaitForCompletion:
    def test_terminal_status_skips_websocket(self, api_config, monkeypatch):
        from veloxq_sdk.api.core.http import RestClient

        def forbidden(self, path):
            msg = 'open_ws must not be called for a terminal job'
            raise AssertionError(msg)

        monkeypatch.setattr(RestClient, 'open_ws', forbidden)
        for status in ('completed', 'failed', 'canceled'):
            make_job(status=status).wait_for_completion()

    def test_waits_until_finished(self, api_config, ws_factory):
        from conftest import FakeWS

        ws = FakeWS([
            json.dumps(update_json(finished=False)).encode(),
            json.dumps(update_json(finished=True, status='canceled', resultAvailable=True)).encode(),
        ])
        paths = ws_factory(ws)

        job = make_job()
        with pytest.warns(JobCancelledWarning):
            job.wait_for_completion()
        assert job.status == 'canceled'
        assert job.result_available is True
        assert paths == ['jobs/j1/status-updates']
        assert ws.recv_calls == 2

    def test_missing_result_available_stays_unknown(self, api_config, ws_factory):
        from conftest import FakeWS

        ws_factory(FakeWS([
            json.dumps(update_json(finished=True, status='completed')).encode(),
        ]))

        job = make_job()
        job.wait_for_completion()
        assert job.result_available is None

    def test_refresh_updates_fields(self, api_config, ws_factory):
        from conftest import FakeWS

        ws_factory(FakeWS([
            json.dumps(
                update_json(
                    finished=True,
                    status='completed',
                    statusMessage='Job ended',
                ),
            ).encode(),
        ]))

        job = make_job()
        job.wait_for_completion(refresh=True)
        assert job.status == 'completed'
        assert job.status_message == 'Job ended'
        assert job.statistics.usage_time == 1.5
        assert job.statistics.total_cost == 0.25
        assert [entry.name for entry in job.timeline] == [
            JobStatus.CREATED.value, JobStatus.RUNNING.value,
        ]
        assert job.updated_at.year == 2026

    def test_canceled_job_warns_with_status_message(self, api_config, ws_factory):
        from conftest import FakeWS

        ws_factory(FakeWS([
            json.dumps(update_json(finished=False)).encode(),
            json.dumps(
                update_json(finished=True, status='canceled', statusMessage='job timeout'),
            ).encode(),
        ]))

        with pytest.warns(JobCancelledWarning) as record:
            make_job().wait_for_completion()
        assert [str(w.message) for w in record] == ['Job j1 Cancelled: job timeout']
        assert record[0].filename == __file__

    def test_completed_job_does_not_warn(self, api_config, ws_factory):
        from conftest import FakeWS

        ws_factory(FakeWS([
            json.dumps(update_json(finished=True, status='completed')).encode(),
        ]))

        with warnings.catch_warnings():
            warnings.simplefilter('error')
            make_job().wait_for_completion()

    def test_timeout_raises(self, api_config, ws_factory):
        from conftest import FakeWS

        def slow_unfinished():
            time.sleep(0.05)
            return json.dumps(update_json(finished=False)).encode()

        ws_factory(FakeWS([slow_unfinished, slow_unfinished]))
        job = make_job()
        with pytest.raises(TimeoutError, match='timed out'):
            job.wait_for_completion(timeout=0.01)


class TestGetJobUpdates:
    def test_yields_updates_and_mutates_job(self, api_config, ws_factory):
        from conftest import FakeWS

        ws_factory(FakeWS([
            json.dumps(update_json(finished=False)).encode(),
            json.dumps(
                update_json(
                    finished=True,
                    status='completed',
                    statusMessage='done',
                    resultAvailable=True,
                ),
            ).encode(),
        ]))

        job = make_job()
        updates = list(job.get_job_updates())
        assert [u.finished for u in updates] == [False, True]
        assert [u.result_available for u in updates] == [None, True]
        assert job.status == 'completed'
        assert job.status_message == 'done'
        assert job.result_available is True
        assert job.statistics.usage_time == 1.5

    def test_timeout_raises(self, api_config, ws_factory):
        from conftest import FakeWS

        def slow_unfinished():
            time.sleep(0.05)
            return json.dumps(update_json(finished=False)).encode()

        ws_factory(FakeWS([slow_unfinished, slow_unfinished]))
        job = make_job()
        with pytest.raises(TimeoutError, match='timed out'):
            list(job.get_job_updates(timeout=0.01))


class TestStatusStream:
    def test_recv_waits_at_most_the_remaining_timeout(self, api_config, ws_factory):
        from conftest import FakeWS

        ws = FakeWS([TimeoutError()])
        ws_factory(ws)
        with pytest.raises(TimeoutError, match='timed out after 5 seconds'):
            make_job().wait_for_completion(timeout=5)
        (recv_timeout,) = ws.recv_timeouts
        assert 0 < recv_timeout <= 5

    def test_recv_blocks_without_timeout(self, api_config, ws_factory):
        from conftest import FakeWS

        ws = FakeWS([json.dumps(update_json(finished=True, status='completed')).encode()])
        ws_factory(ws)
        make_job().wait_for_completion()
        assert ws.recv_timeouts == [None]

    def test_closing_updates_closes_the_socket(self, api_config, ws_factory, monkeypatch):
        from contextlib import contextmanager

        from conftest import FakeWS
        from veloxq_sdk.api.core.http import RestClient

        closed = []

        @contextmanager
        def tracking_open_ws(_self, path):
            try:
                yield FakeWS([json.dumps(update_json(finished=False)).encode()])
            finally:
                closed.append(path)

        monkeypatch.setattr(RestClient, 'open_ws', tracking_open_ws)
        updates = make_job().get_job_updates()
        next(updates)
        updates.close()
        assert closed == ['jobs/j1/status-updates']


def ping_timeout() -> ConnectionClosedError:
    return ConnectionClosedError(
        rcvd=None, sent=Close(1011, 'keepalive ping timeout'), rcvd_then_sent=None,
    )


def handshake_rejected(status: int) -> InvalidStatus:
    return InvalidStatus(Response(status, 'rejected', Headers(), b''))


@pytest.fixture
def sleeps(monkeypatch):
    """Record reconnect delays instead of sleeping."""
    delays = []
    monkeypatch.setattr(jobs_module.time, 'sleep', delays.append)
    return delays


class TestStatusReconnect:
    def test_wait_reconnects_after_ping_timeout(self, api_config, ws_factory, sleeps, caplog):
        from conftest import FakeWS

        paths = ws_factory(
            FakeWS([json.dumps(update_json(finished=False)).encode(), ping_timeout()]),
            FakeWS([json.dumps(update_json(finished=True, status='completed')).encode()]),
        )
        job = make_job()
        with caplog.at_level('WARNING', logger='veloxq_sdk.api.jobs'):
            job.wait_for_completion()
        assert job.status == 'completed'
        assert paths == ['jobs/j1/status-updates'] * 2
        assert sleeps == [1.0]
        assert 'keepalive ping timeout' in caplog.text

    def test_wait_retries_unreachable_server_with_backoff(self, api_config, ws_factory, sleeps):
        from conftest import FakeWS

        paths = ws_factory(
            OSError('Network is unreachable'),
            TimeoutError('timed out during opening handshake'),
            FakeWS([json.dumps(update_json(finished=True, status='completed')).encode()]),
        )
        job = make_job()
        job.wait_for_completion()
        assert job.status == 'completed'
        assert len(paths) == 3
        assert sleeps == [1.0, 2.0]

    def test_backoff_resets_after_a_message(self, api_config, ws_factory, sleeps):
        from conftest import FakeWS

        ws_factory(
            OSError('down'),
            FakeWS([json.dumps(update_json(finished=False)).encode(), ping_timeout()]),
            FakeWS([json.dumps(update_json(finished=True, status='completed')).encode()]),
        )
        make_job().wait_for_completion()
        assert sleeps == [1.0, 1.0]

    def test_gives_up_after_reconnect_timeout(self, api_config, ws_factory, sleeps):
        cause = OSError('Network is unreachable')
        ws_factory(cause)
        with pytest.raises(ConnectionError, match="Job.from_id\\('j1'\\)") as info:
            make_job().wait_for_completion(reconnect_timeout=0)
        assert info.value.__cause__ is cause
        assert sleeps == []

    def test_server_that_closes_without_messages_exhausts_reconnect_timeout(
        self, api_config, ws_factory, monkeypatch,
    ):
        from conftest import FakeWS

        clock = [0.0]
        monkeypatch.setattr(jobs_module.time, 'monotonic', lambda: clock[0])
        monkeypatch.setattr(jobs_module.time, 'sleep', lambda s: clock.__setitem__(0, clock[0] + s))
        paths = ws_factory(*(FakeWS([ping_timeout()]) for _ in range(20)))
        with pytest.raises(ConnectionError, match='within 10 seconds'):
            make_job().wait_for_completion(reconnect_timeout=10)
        assert len(paths) == 5  # opened at t = 0, 1, 3, 7, 15

    @pytest.mark.parametrize('status', [401, 403, 404])
    def test_rejected_handshake_is_not_retried(self, api_config, ws_factory, sleeps, status):
        rejection = handshake_rejected(status)
        paths = ws_factory(rejection)
        with pytest.raises(InvalidStatus) as info:
            make_job().wait_for_completion()
        assert info.value is rejection
        assert len(paths) == 1
        assert sleeps == []

    def test_timeout_bounds_reconnect_wait(self, api_config, ws_factory, monkeypatch):
        clock = [0.0]
        monkeypatch.setattr(jobs_module.time, 'monotonic', lambda: clock[0])
        delays = []

        def sleep(seconds):
            delays.append(seconds)
            clock[0] += seconds

        monkeypatch.setattr(jobs_module.time, 'sleep', sleep)
        ws_factory(*(OSError('down') for _ in range(10)))
        with pytest.raises(TimeoutError, match='timed out after 2.5 seconds'):
            make_job().wait_for_completion(timeout=2.5)
        assert delays == [1.0, 1.5]

    def test_updates_continue_across_reconnect(self, api_config, ws_factory, sleeps):
        from conftest import FakeWS

        ws_factory(
            FakeWS([json.dumps(update_json(finished=False)).encode(), ping_timeout()]),
            FakeWS([json.dumps(update_json(finished=True, status='completed')).encode()]),
        )
        job = make_job()
        updates = list(job.get_job_updates())
        assert [u.finished for u in updates] == [False, True]
        assert job.status == 'completed'

    @pytest.mark.parametrize('status', [429, 500, 503])
    def test_server_side_rejection_is_retried(self, api_config, ws_factory, sleeps, status):
        from conftest import FakeWS

        paths = ws_factory(
            handshake_rejected(status),
            FakeWS([json.dumps(update_json(finished=True, status='completed')).encode()]),
        )
        job = make_job()
        job.wait_for_completion()
        assert job.status == 'completed'
        assert len(paths) == 2
        assert sleeps == [1.0]


class TestJobEndpoints:
    def test_get_job_logs_params_and_parsing(self, mock_api):
        mock_api.add('GET', '/jobs/j1/logs', json=[
            {
                'timestamp': '2026-01-01T00:00:00Z',
                'category': 'ERROR',
                'message': 'boom',
            },
        ])
        logs = make_job().get_job_logs(
            category=LogCategory.ERROR,
            time_period=TimePeriod.LAST_HOUR,
            msg='boom',
        )
        assert logs[0].message == 'boom'
        params = mock_api.calls('GET', '/jobs/j1/logs')[0].url.params
        assert params['category'] == 'ERROR'
        assert params['time_period'] == 'lastHour'
        assert params['q'] == 'boom'

    def test_get_result_metadata(self, mock_api):
        mock_api.add('GET', '/jobs/j1/result_metadata', json={
            'type': 'default',
            'items': [{'name': 'energy', 'label': 'Energy', 'values': [1.0]}],
        })
        metadata = make_job().get_result_metadata()
        assert metadata.type == 'default'
        assert metadata.items[0].name == 'energy'

    def test_refresh(self, mock_api):
        mock_api.add('GET', '/jobs/j1', json=job_json(status='completed'))
        job = make_job()
        job.refresh()
        assert job.status == 'completed'

    def test_cancel_posts_without_refreshing(self, mock_api):
        mock_api.add(
            'POST', '/jobs/j1/cancel', json={'message': 'Job cancel requested'},
        )
        job = make_job()
        job.cancel()
        assert mock_api.calls('POST', '/jobs/j1/cancel')
        assert not mock_api.calls('GET', '/jobs/j1')
        assert job.status == 'running'

    def test_refresh_id_mismatch_raises(self, mock_api):
        mock_api.add('GET', '/jobs/j1', json=job_json(job_id='other'))
        with pytest.raises(ValueError, match='ID mismatch'):
            make_job().refresh()

    def test_from_id(self, mock_api):
        mock_api.add('GET', '/jobs/j1', json=job_json())
        assert Job.from_id('j1').id == 'j1'

    def test_get_jobs_filters(self, mock_api):
        mock_api.add('GET', '/jobs', json={'data': [job_json()]})
        jobs = Job.get_jobs(
            status=JobStatus.COMPLETED,
            created_at=PeriodFilter.LAST_WEEK,
            limit=5,
        )
        assert jobs[0].id == 'j1'
        params = mock_api.calls('GET', '/jobs')[0].url.params
        assert params['status'] == 'completed'
        assert params['createdAt'] == 'lastWeek'
        assert params['_limit'] == '5'


class TestDownloadResult:
    def test_streams_to_file(self, mock_api):
        mock_api.add('GET', '/jobs/j1/result', text='"https://blob.test/res"')
        mock_api.add('GET', '/res', content=b'result-bytes')
        buffer = io.BytesIO()
        make_job(status='completed', resultAvailable=True).download_result(buffer)
        assert buffer.getvalue() == b'result-bytes'

    def test_canceled_job_with_a_result_downloads(self, mock_api):
        mock_api.add('GET', '/jobs/j1/result', text='"https://blob.test/res"')
        mock_api.add('GET', '/res', content=b'partial')
        buffer = io.BytesIO()
        make_job(status='canceled', resultAvailable=True).download_result(buffer)
        assert buffer.getvalue() == b'partial'

    def test_refreshes_then_fails_without_a_result(self, mock_api):
        mock_api.add('GET', '/jobs/j1', json=job_json(status='canceled', resultAvailable=False))
        with pytest.raises(RuntimeError, match='has no result'):
            make_job().download_result(io.BytesIO())
        assert mock_api.calls('GET', '/jobs/j1')

    def test_missing_result_error_includes_status_message(self, mock_api):
        mock_api.add('GET', '/jobs/j1', json=job_json(
            status='failed', resultAvailable=False, statusMessage='out of memory',
        ))
        with pytest.raises(RuntimeError, match=r'has no result \(status: failed\): out of memory'):
            make_job().download_result(io.BytesIO())

    def test_refresh_to_completed_allows_download(self, mock_api):
        mock_api.add('GET', '/jobs/j1', json=job_json(status='completed', resultAvailable=True))
        mock_api.add('GET', '/jobs/j1/result', text='"https://blob.test/res"')
        mock_api.add('GET', '/res', content=b'ok')
        buffer = io.BytesIO()
        make_job(status='running').download_result(buffer)
        assert buffer.getvalue() == b'ok'

    def test_completed_job_without_result_flag_downloads(self, mock_api):
        mock_api.add('GET', '/jobs/j1/result', text='"https://blob.test/res"')
        mock_api.add('GET', '/res', content=b'ok')
        buffer = io.BytesIO()
        make_job(status='completed').download_result(buffer)
        assert buffer.getvalue() == b'ok'
        assert not mock_api.calls('GET', '/jobs/j1')

    def test_failed_job_without_result_flag_raises(self, mock_api):
        mock_api.add('GET', '/jobs/j1', json=job_json(status='failed'))
        with pytest.raises(RuntimeError, match='has no result'):
            make_job(status='failed').download_result(io.BytesIO())

    def test_temp_result_downloads_once(self, mock_api, monkeypatch, tmp_path):
        monkeypatch.setattr(
            'veloxq_sdk.api.jobs.gettempdir', lambda: str(tmp_path),
        )
        mock_api.add('GET', '/jobs/j1/result', text='"https://blob.test/res"')
        mock_api.add('GET', '/res', content=b'cached')

        job = make_job(status='completed', resultAvailable=True)
        first = job._get_temp_result()
        assert first.read_bytes() == b'cached'
        requests_after_first = len(mock_api.requests)
        second = job._get_temp_result()
        assert second == first
        assert len(mock_api.requests) == requests_after_first


class TestSaveResult:
    def test_copies_cached_file(self, monkeypatch, tmp_path):
        cached = tmp_path / 'cached.hdf5'
        cached.write_bytes(b'result-payload')
        monkeypatch.setattr(Job, '_get_temp_result', lambda self: cached)

        target = tmp_path / 'saved.h5'
        make_job(status='completed').save_result(target)
        assert target.read_bytes() == b'result-payload'


class TestVeloxSampleSet:
    def test_from_result_with_labels_and_extras(self, tmp_path):
        path = tmp_path / 'result.h5'
        write_result_h5(
            path,
            states=[[1, -1], [1, -1], [-1, 1]],
            energies=[-1.0, -1.0, -1.0],
            metadata={'solver': 'veloxq'},
            labels=['a', 'b'],
            extra={'truncated': 1},
        )
        with h5py.File(path, 'r') as hdf:
            sampleset = VeloxSampleSet.from_result(hdf)

        assert set(sampleset.variables) == {'a', 'b'}
        assert sampleset.info['solver'] == 'veloxq'
        assert sampleset.info['truncated'] == 1
        # duplicate states are aggregated
        assert len(sampleset) == 2
        assert sorted(sampleset.record.num_occurrences.tolist()) == [1, 2]

    def test_vartype_defaults_to_spin_without_attribute(self, tmp_path):
        path = tmp_path / 'result.h5'
        write_result_h5(path, states=[[1, -1]], energies=[-1.0], metadata={})
        with h5py.File(path, 'r') as hdf:
            sampleset = VeloxSampleSet.from_result(hdf)
        assert sampleset.vartype is dimod.SPIN

    @pytest.mark.parametrize(
        'var_type',
        [
            'BINARY',
            # the solver writes fixed-length strings, read back as bytes
            np.bytes_(b'BINARY'),
        ],
    )
    def test_vartype_follows_spectrum_attribute(self, tmp_path, var_type):
        path = tmp_path / 'result.h5'
        write_result_h5(
            path,
            states=[[1, 0], [0, 1]],
            energies=[-1.0, -2.0],
            metadata={},
            attrs={'type': np.bytes_(b'Spectrum'), 'var_type': var_type},
        )
        with h5py.File(path, 'r') as hdf:
            sampleset = VeloxSampleSet.from_result(hdf)
        assert sampleset.vartype is dimod.BINARY
        assert sampleset.first.sample == {0: 0, 1: 1}

    def test_energy_and_sample_properties(self, tmp_path):
        path = tmp_path / 'result.h5'
        write_result_h5(
            path,
            states=[[1, -1]],
            energies=[-2.5],
            metadata={},
        )
        with h5py.File(path, 'r') as hdf:
            sampleset = VeloxSampleSet.from_result(hdf)
        assert sampleset.energy.tolist() == [-2.5]
        assert sampleset.sample.tolist() == [[1, -1]]

    def test_result_property_uses_cached_file(self, monkeypatch, tmp_path):
        path = tmp_path / 'result.h5'
        write_result_h5(
            path,
            states=[[1, -1]],
            energies=[-1.0],
            metadata={},
        )
        monkeypatch.setattr(Job, '_get_temp_result', lambda self: path)
        job = make_job(status='completed')
        assert job.result.energy.tolist() == [-1.0]
        # cached_property: second access does not re-read
        monkeypatch.setattr(
            Job,
            '_get_temp_result',
            lambda self: (_ for _ in ()).throw(AssertionError('re-read')),
        )
        assert job.result.energy.tolist() == [-1.0]
