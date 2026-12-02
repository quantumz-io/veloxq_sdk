"""VeloxQ API Jobs Module.

This module provides classes and methods to manage jobs in the VeloxQ API. It includes
functionality for creating, retrieving, monitoring, and managing job results, logs, and
associated metadata.
"""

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

from __future__ import annotations

import json
import logging
import time
import typing as t
import warnings
from contextlib import closing
from datetime import datetime
from enum import Enum
from functools import cached_property
from http import HTTPStatus
from os import PathLike
from pathlib import Path
from shutil import copyfile
from tempfile import NamedTemporaryFile, gettempdir

import h5py
import numpy as np
from dateutil.parser import isoparse
from dimod.sampleset import SampleSet
from dimod.vartypes import as_vartype
from pydantic import BeforeValidator, Field
from websockets.exceptions import ConnectionClosed, InvalidMessage, InvalidStatus

from veloxq_sdk.api.core.base import BaseModel, BasePydanticModel, build_adapters
from veloxq_sdk.api.problems import File

_logger = logging.getLogger(__name__)

_RECONNECT_INITIAL_DELAY = 1.0
_RECONNECT_MAX_DELAY = 30.0


class JobCancelledWarning(UserWarning):
    """Emitted when a job ends canceled while waiting for its completion."""


class LogCategory(Enum):
    """Enumerate all possible categories for job logs.

    Attributes:
        DEBUG (str): Debug messages.
        INFO (str): Informational messages.
        NOTICE (str): Notice messages.
        WARNING (str): Warning messages indicating potential issues.
        ERROR (str): Error messages for failed operations.
        CRITICAL (str): Critical errors needing immediate attention.
        PROGRESS (str): Progress messages to indicate status updates or stages.

    """

    DEBUG = 'DEBUG'
    INFO = 'INFO'
    NOTICE = 'NOTICE'
    WARNING = 'WARNING'
    ERROR = 'ERROR'
    CRITICAL = 'CRITICAL'
    PROGRESS = 'PROGRESS'


class PeriodFilter(Enum):
    """Enumerate possible date filters for retrieving jobs.

    Attributes:
        TODAY (str): Filter to today’s jobs.
        YESTERDAY (str): Filter to jobs created yesterday.
        LAST_WEEK (str): Filter to jobs created in the last week.
        LAST_MONTH (str): Filter to jobs created in the last month.
        LAST_3_MONTHS (str): Filter to jobs created in the last three months.
        LAST_YEAR (str): Filter to jobs created in the last year.
        ALL (str): No date filter (all jobs).

    """

    TODAY = 'today'
    YESTERDAY = 'yesterday'
    LAST_WEEK = 'lastWeek'
    LAST_MONTH = 'lastMonth'
    LAST_3_MONTHS = 'last3Months'
    LAST_YEAR = 'lastYear'
    ALL = 'all'


class TimePeriod(Enum):
    """Enumerate different time periods for filtering job logs.

    Attributes:
        allTime (str): No time filter, retrieves logs from all time.
        lastHour (str): Logs from the last hour.
        last12Hours (str): Logs from the last 12 hours.
        last24Hours (str): Logs from the last 24 hours.
        last3Days (str): Logs from the last three days.
        lastWeek (str): Logs from the last week.
        lastMonth (str): Logs from the last month.

    """

    ALL_TIME = 'allTime'
    LAST_HOUR = 'lastHour'
    LAST_12_HOURS = 'last12Hours'
    LAST_24_HOURS = 'last24Hours'
    LAST_3_DAYS = 'last3Days'
    LAST_WEEK = 'lastWeek'
    LAST_MONTH = 'lastMonth'


class JobStatus(Enum):
    """Enumerate job statuses.

    Attributes:
        CREATED (str): The job has been created but not yet queued or running.
        PENDING (str): The job is in line waiting to be processed.
        RUNNING (str): The job is actively being processed.
        PAUSED (str): The job has been paused (not supported yet).
        CANCELED (str): The job was canceled before completing.
        COMPLETED (str): The job finished successfully.
        FAILED (str): The job encountered an error and did not complete successfully.

    """

    CREATED = 'created'
    PENDING = 'pending'
    RUNNING = 'running'
    PAUSED = 'paused'
    CANCELED = 'canceled'
    COMPLETED = 'completed'
    FAILED = 'failed'


class JobResultType(Enum):
    """Enumerate result types for a job's outcome.

    Attributes:
        MATRIX (str): Indicates matrix-type result data.
        DEFAULT (str): Indicates a default or generic result type.
        PARALLEL_TEMPERING (str): Indicates a result produced by a parallel tempering method.

    """

    MATRIX = 'matrix'
    DEFAULT = 'default'
    PARALLEL_TEMPERING = 'parallelTempering'


@build_adapters
class JobTimelineValue(BasePydanticModel):
    """Represents a single value on the job timeline.

    Attributes:
        name (JobStatus): Status name.
        value (Union[datetime, float]): Timestamp (if event time) or duration in hours (if aggregated).

    """

    name: JobStatus
    value: t.Union[datetime, float] = Field(description='Timestamp or duration in hours')


class JobStatistics(BasePydanticModel):
    """Statistical information about a job's execution.

    Attributes:
        usage_time (float): Amount of usage time in seconds.
        pending_time (float): Time spent in pending state, in seconds.
        running_time (float): Time spent running, in seconds.
        quota_solver_time (float): Solver time used for quota calculation, in seconds.
        cost_solver_time (float): Solver time used for cost calculation, in seconds.
        solver_cost (float): The solver's cost in dollars per second.
        solver_usage_scale (float): Scaling factor for solver quota usage.
        backend_cost_scale (float): Scaling factor for backend cost.
        backend_usage_scale (float): Scaling factor for backend quota usage.
        total_cost (float): Total cost of the job in dollars.
        total_quota_usage (int): Total job quota usage.

    """

    usage_time: float = Field(default=0.0, description='Usage time in seconds')
    pending_time: float = Field(default=0.0, description='Pending time in seconds')
    running_time: float = Field(default=0.0, description='Running time in seconds')
    quota_solver_time: float = Field(
        default=0.0,
        description='Solver time that was used for quota calculation in seconds',
    )
    cost_solver_time: float = Field(
        default=0.0,
        description='Solver time that was used for cost calculation in seconds',
    )
    solver_cost: float = Field(
        default=0.0, description='Solver cost in dollars per second',
    )
    solver_usage_scale: float = Field(
        default=1.0, description='Scaling factor for solver quota usage',
    )
    backend_cost_scale: float = Field(
        default=1.0, description='Scaling factor for backend cost',
    )
    backend_usage_scale: float = Field(
        default=1.0, description='Scaling factor for backend quota usage',
    )
    total_cost: float = Field(
        default=0.0, description='Total cost of the job in dollars',
    )
    total_quota_usage: int = Field(default=0, description='Total job quota usage')


class JobResultDataItem(BasePydanticModel):
    """Data item within a job result metadata, including name, label, and values.

    Attributes:
        name (str): The data item's name.
        label (str): A human-readable label.
        values (List[Union[float, str]]): One or more data points.

    """

    name: str
    label: str
    values: list[t.Union[float, str]] = []


class JobResultData(BasePydanticModel):
    """metadata about the results of a job execution.

    Attributes:
        type (JobResultType): Indicator of how the result data is structured.
        items (List[JobResultDataItem]): A list of result data items.

    """

    type: JobResultType
    items: list[JobResultDataItem] = []


class JobParameterSchema(BasePydanticModel):
    """Schema for solver's paramteres used (name and value).

    Attributes:
        name (str): The parameter name.
        value (Any): The parameter value, which can be any serializable type.

    """

    name: str
    value: t.Any


@build_adapters
class JobLogsRow(BasePydanticModel):
    """Represents a job log entry.

    Attributes:
        timestamp (Optional[datetime]): When the log entry was recorded.
        category (LogCategory): The category of the log message.
        message (str): The text of the log message.

    """

    timestamp: t.Optional[datetime] = None
    category: LogCategory
    message: str

    def __str__(self) -> str:
        return f'{self.timestamp} [{self.category}] {self.message}'


class JobUpdate(BasePydanticModel):
    statistics: JobStatistics
    timeline: list[JobTimelineValue]
    finished: bool = False
    status: JobStatus
    status_message: t.Optional[str] = None
    updated_at: datetime
    result_available: t.Optional[bool] = None


@build_adapters
class Job(BaseModel):
    """A class representing a job in the VeloxQ API platform.

    Attributes:
        created_at (datetime): The date/time when the job was created.
        updated_at (datetime): The date/time when the job was last updated.
        status (JobStatus): The current status of the job (e.g., RUNNING, COMPLETED).
        result_available (bool | None): Whether the job saved a result. A
            canceled job may have one. None when the server does not report
            it, in which case only a completed job counts as having a result.
        statistics (JobStatistics): Execution statistics (time usage, cost, etc.).
        timeline (List[JobTimelineValue]): A chronological list of status changes.

    """

    created_at: datetime = Field(
        description='The date and time when the job was created.',
    )
    updated_at: datetime = Field(
        description='The date and time when the job was last updated.',
    )
    status: JobStatus = Field(
        description='The current status of the job.',
    )
    status_message: t.Optional[str] = Field(
        default=None,
        description='Additional information about the job status, if available.',
    )
    result_available: t.Optional[bool] = Field(
        default=None,
        description=(
            'Whether the job saved a result. A canceled job may have one. '
            'None when the server does not report it.'
        ),
    )

    statistics: JobStatistics = Field(
        default_factory=JobStatistics,
        description='Statistics about the job execution.',
    )
    timeline: list[JobTimelineValue] = Field(
        default_factory=list,
        description='Timeline of the job status changes.',
    )

    file: t.Optional[
        t.Annotated[File, BeforeValidator(File.model_validate)]
    ] = Field(
        default=None,
    )

    def get_job_updates(
        self,
        timeout: float | None = None,
        *,
        reconnect_timeout: float | None = 300,
    ) -> t.Generator[JobUpdate, None, None]:
        """Get real-time updates for the job.

        A dropped status connection is reopened. The server sends the current
        status on every new connection, so no update is lost.

        Args:
            timeout (float | None): Maximum time in seconds to wait for the job
                to finish. If None, wait indefinitely.
            reconnect_timeout (float | None): Maximum time in seconds without
                a working status connection before giving up. If None, keep
                reconnecting indefinitely.

        Raises:
            TimeoutError: If the job does not finish by `timeout` seconds.
            ConnectionError: If the status connection stays down for
                `reconnect_timeout` seconds. The job may still be running.

        """
        with closing(self._status_messages(timeout, reconnect_timeout)) as messages:
            for message in messages:
                update = JobUpdate.model_validate_json(message)
                self.status = update.status
                self.status_message = update.status_message
                self.result_available = update.result_available
                self.updated_at = update.updated_at
                self.statistics = update.statistics
                self.timeline = update.timeline
                yield update
                if update.finished:
                    return

    def wait_for_completion(
        self,
        timeout: float | None = None,
        *,
        refresh: bool = False,
        reconnect_timeout: float | None = 300,
    ) -> None:
        """Wait for the job to complete.

        A dropped status connection is reopened. The server sends the current
        status on every new connection, so no update is lost. A job that ends
        canceled emits ``JobCancelledWarning`` with its status message. A job
        that exceeds its solver ``timeout`` parameter ends canceled with
        ``job timeout``.

        Args:
            timeout (float | None): Maximum time in seconds to wait for completion.
                                    If None, wait indefinitely.
            refresh (bool): If True, automatically refresh the job data after completion
                            with the latest data from the API. Default is False.
            reconnect_timeout (float | None): Maximum time in seconds without
                a working status connection before giving up. If None, keep
                reconnecting indefinitely.

        Raises:
            TimeoutError: If the job does not complete by 'timeout' seconds.
            ConnectionError: If the status connection stays down for
                `reconnect_timeout` seconds. The job may still be running.

        """
        terminal_statuses = {
            JobStatus.COMPLETED.value,
            JobStatus.FAILED.value,
            JobStatus.CANCELED.value,
        }
        if self.status in terminal_statuses:
            return
        status_update = {}
        with closing(self._status_messages(timeout, reconnect_timeout)) as messages:
            for message in messages:
                status_update = json.loads(message)
                if status_update['finished']:
                    break

        self.status = status_update['status']
        self.result_available = status_update.get('resultAvailable')
        if self.status == JobStatus.CANCELED.value:
            warnings.warn(
                f"Job {self.id} Cancelled: {status_update.get('statusMessage')}",
                JobCancelledWarning,
                stacklevel=2,
            )
        if refresh:
            self.statistics = JobStatistics.model_validate(status_update['statistics'])
            self.timeline = JobTimelineValue.adapters.list.validate_python(status_update['timeline'])
            self.status_message = status_update.get('statusMessage')
            self.updated_at = isoparse(status_update['updatedAt'])

    def _status_messages(
        self,
        timeout: float | None,
        reconnect_timeout: float | None,
    ) -> t.Generator[bytes, None, None]:
        """Yield raw status-update messages, reopening the socket when it drops.

        The connection counts as down from the last received message, so a
        server that accepts the socket and closes it without sending anything
        still exhausts `reconnect_timeout`.
        """
        start = time.monotonic()
        deadline = None if timeout is None else start + timeout
        last_message = start
        delay = _RECONNECT_INITIAL_DELAY
        while True:
            try:
                with self.http.open_ws(f'jobs/{self.id}/status-updates') as ws:
                    while True:
                        remaining = None
                        if deadline is not None:
                            remaining = deadline - time.monotonic()
                        if remaining is not None and remaining <= 0:
                            break
                        try:
                            message = ws.recv(remaining, decode=False)
                        except TimeoutError:
                            break
                        last_message = time.monotonic()
                        delay = _RECONNECT_INITIAL_DELAY
                        yield message
            except (ConnectionClosed, InvalidMessage, InvalidStatus, OSError) as err:
                if not _is_transient(err):
                    raise
                down_for = time.monotonic() - last_message
                if reconnect_timeout is not None and down_for >= reconnect_timeout:
                    msg = (
                        f'Lost the status connection for Job {self.id} and could not '
                        f'reconnect within {reconnect_timeout} seconds. The job may '
                        f'still be running. Resume with '
                        f'Job.from_id({self.id!r}).wait_for_completion().'
                    )
                    raise ConnectionError(msg) from err
                wait = delay
                if deadline is not None:
                    wait = min(wait, max(deadline - time.monotonic(), 0))
                _logger.warning(
                    'Status connection for Job %s failed (%s). Reconnecting in %.1f s.',
                    self.id, err, wait,
                )
                time.sleep(wait)
                delay = min(delay * 2, _RECONNECT_MAX_DELAY)
                if deadline is None or time.monotonic() < deadline:
                    continue
            msg = (
                f'Waiting for Job {self.id} completion timed '
                f'out after {timeout} seconds.'
            )
            raise TimeoutError(msg)

    def get_job_logs(
        self,
        category: LogCategory | None = None,
        time_period: TimePeriod = TimePeriod.ALL_TIME,
        msg: str | None = None,
    ) -> list[JobLogsRow]:
        """Retrieve the logs of this job.

        Args:
            category (LogCategory | None): If provided, filters logs by this category.
            time_period (TimePeriod): Restricts logs to a specific time window (default ALL_TIME).
            msg (str | None): If provided, filters logs by message substring.

        Returns:
            list[JobLogsRow]: The job's logs matching the filters.

        Usage:
            ```python
            job = Job.from_id('job123')
            logs = job.get_job_logs(category=LogCategory.ERROR, time_period=TimePeriod.LAST_HOUR)
            for log in logs:
                print(log)
            ```

        """
        params: dict[str, str] = {'time_period': time_period.value}
        if category:
            params['category'] = category.value
        if msg:
            params['q'] = msg

        response = self.http.get(f'jobs/{self.id}/logs', params=params)
        response.raise_for_status()
        return JobLogsRow._from_list_response(response)

    def get_result_metadata(self) -> JobResultData:
        """Get the job result metadata.

        Returns:
            JobResultData: Metadata about the job's result, including type and items.

        """
        response = self.http.get(f'jobs/{self.id}/result_metadata')
        return JobResultData._from_response(response)

    @cached_property
    def result(self) -> VeloxSampleSet:
        """Get the result of the job.

        Returns:
            VeloxSampleSet: A SampleSet object containing the job's result data.
        """
        temp_file = self._get_temp_result()
        with h5py.File(temp_file, 'r') as file:
            return VeloxSampleSet.from_result(file)

    def save_result(self, path:  str | bytes | PathLike) -> None:
        """Save the job hdf5 result to a local file."""
        copyfile(self._get_temp_result(), path)

    def _has_result(self) -> bool:
        if self.result_available is None:
            return self.status == JobStatus.COMPLETED.value
        return self.result_available

    def download_result(self, file: t.IO[bytes], chunk_size: int = 1024 * 1024) -> None:
        """Download the result.

        Args:
            file (t.IO[bytes]): The destination file-like object to write the content to.
            chunk_size (int): The size (in bytes) of each chunk read from the response. 
                Default is 1 MB.

        """
        if not self._has_result():
            self.refresh()
            if not self._has_result():
                msg = f'Job {self.id} has no result (status: {self.status})'
                if self.status_message:
                    msg += f': {self.status_message}'
                raise RuntimeError(msg)

        download_url = self.http.get(f'jobs/{self.id}/result')
        download_url.raise_for_status()
        with self.http.storage.stream('GET', download_url.text.strip("'").strip('"')) as response:
            response.raise_for_status()
            for chunk in response.iter_bytes(chunk_size):
                file.write(chunk)

    def cancel(self) -> None:
        """Request a job to be canceled.

        The job ends through its normal updates, as ``canceled`` unless the
        solver had already finished. Use ``wait_for_completion`` to observe
        the final status.

        Raises:
            httpx.HTTPStatusError: The platform rejected the request, for
                example because the job already finished.

        """
        response = self.http.post(f'jobs/{self.id}/cancel')
        response.raise_for_status()

    def refresh(self) -> None:
        """Refresh the job data from the API."""
        self._update_from_response(self.http.get(f'jobs/{self.id}'))

    @classmethod
    def get_jobs(
        cls,
        status: JobStatus | None = None,
        created_at: PeriodFilter | None = None,
        limit: int = 1000,
    ) -> t.Sequence[Job]:
        """Get a list of jobs from the server.

        Args:
            status (JobStatus | None): Filter jobs by this status if provided.
            created_at (PeriodFilter | None): Filter jobs by creation date (TODAY, YESTERDAY, etc.).
            limit (int): Maximum number of jobs to return (default 1000).

        Returns:
            list[Job]: A list of Job objects matching the filters.

        """
        params: dict[str, int | str] = {
            '_page': 1,
            '_limit': limit,
            '_sort': 'created_at',
            '_order': 'desc',
        }
        if status:
            params['status'] = status.value
        if created_at:
            params['createdAt'] = created_at.value

        response = cls._http.get('jobs', params=params)
        return cls._from_paginated_response(response)

    @classmethod
    def from_id(cls, job_id: str) -> "Job":
        """Get a Job by its ID.

        Args:
            job_id (str): The ID of the job to retrieve.

        Returns:
            Job: The matching job object.

        """
        response = cls._http.get(f'jobs/{job_id}')
        return cls._from_response(response)

    def _get_temp_result(self) -> Path:
        """Get the temporary cached result file.

        Return the local Path object pointing to the cached job result. If the file is
        missing or has zero length, the result is downloaded.

        Returns:
            Path: Cached HDF5 file containing the job's result.

        """
        temp_file = (Path(gettempdir()) / self.id).with_suffix('.hdf5')
        if temp_file.exists() and temp_file.stat().st_size > 0:
            return temp_file

        part = NamedTemporaryFile(
            dir=temp_file.parent, prefix=f'{self.id}.', suffix='.part', delete=False,
        )
        part_path = Path(part.name)
        try:
            with part:
                self.download_result(part)
            part_path.replace(temp_file)
        finally:
            part_path.unlink(missing_ok=True)
        return temp_file


def _is_transient(err: Exception) -> bool:
    """Whether reopening the status socket may succeed after `err`.

    A rejected handshake is retried only for server-side and rate-limit
    statuses. Authentication and missing-job rejections are final.
    """
    if isinstance(err, InvalidStatus):
        status = err.response.status_code
        return (
            status >= HTTPStatus.INTERNAL_SERVER_ERROR
            or status == HTTPStatus.TOO_MANY_REQUESTS
        )
    return True


class VeloxSampleSet(SampleSet):
    """A SampleSet class for VeloxQ API results.

    This class extends the dimod SampleSet to handle results from VeloxQ jobs,
    specifically designed to work with HDF5 files containing job results.

    See [dimod.sampleset.SampleSet](https://docs.dwavequantum.com/en/latest/ocean/api_ref_dimod/sampleset.html#dimod.SampleSet)
    for more details on the implementation and usage of SampleSet.
    """

    @property
    def energy(self) -> np.ndarray:
        """Get the energies of the samples.

        Returns:
            np.ndarray: An array of energies corresponding to the samples.

        """
        return self.record.energy

    @property
    def sample(self) -> np.ndarray:
        """Get the states of the samples.

        Returns:
            np.ndarray: An array of sample states.

        """
        return self.record.sample

    @classmethod
    def from_result(cls, file: h5py.File) -> VeloxSampleSet:
        """Create a VeloxSampleSet from an HDF5 file.

        The vartype comes from the `var_type` attribute of the `Spectrum`
        group. A spectrum without that attribute is SPIN.

        Args:
            file (h5py.File): The HDF5 file containing the samples.

        Returns:
            VeloxSampleSet: A SampleSet object created from the HDF5 file.

        """
        spectrum = file['Spectrum']
        samples = spectrum['states']
        energies = spectrum['energies']

        info = json.loads(spectrum['metadata'][()])

        labels = spectrum.get('labels', None)

        for key in spectrum.keys() - {'states', 'energies', 'metadata', 'labels'}:
            info[key] = spectrum[key][()]

        # The solver writes fixed-length string attributes, which h5py
        # returns as bytes.
        var_type = spectrum.attrs.get('var_type', 'SPIN')
        if isinstance(var_type, bytes):
            var_type = var_type.decode()

        sampleset = cls.from_samples(
            samples,
            energy=energies,
            vartype=as_vartype(var_type),
            info=info,
            aggregate_samples=True,
        )

        if labels is not None:
            sampleset.relabel_variables(dict(enumerate(labels.asstr(encoding='utf-8'))))

        return sampleset
