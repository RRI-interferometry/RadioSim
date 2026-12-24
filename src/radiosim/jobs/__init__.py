"""The job layer: run ids, per-run status records, cancel and notification.

Every ``Simulator.run()`` stamps its result with a run id
(:func:`~radiosim.jobs.ids.new_run_id`).  Inside :func:`~radiosim.jobs.lifecycle.job`
(which every CLI run uses) the run also keeps a status record outside its run
directory, reports progress, can be cancelled from another terminal
(``radiosim runs cancel``) and runs a finish notification the user named.
Nothing here runs a server, a daemon or a socket.

``radiosim.jobs.hooks`` is the only module the solvers import; it is cheap and
a no-op without a job.  Importing this package does not import the solvers.
"""

from radiosim.jobs.hooks import RunCancelled, active_job
from radiosim.jobs.ids import InvalidRunIdError, new_run_id, validate_run_id
from radiosim.jobs.lifecycle import CANCELLED_EXIT_STATUS, RunJob, job
from radiosim.jobs.paths import (
    RUNS_DIR_ENV,
    RunsDirectory,
    RunsDirectoryAmbiguousError,
    resolve_runs_directory,
)
from radiosim.jobs.record import (
    RECORD_SCHEMA,
    RUN_STATES,
    InvalidRunRecordError,
    RunRecord,
    describe_liveness,
    displayed_state,
    iter_records,
    read_record,
)

__all__ = [
    "CANCELLED_EXIT_STATUS",
    "RECORD_SCHEMA",
    "RUNS_DIR_ENV",
    "RUN_STATES",
    "InvalidRunIdError",
    "InvalidRunRecordError",
    "RunCancelled",
    "RunJob",
    "RunRecord",
    "RunsDirectory",
    "RunsDirectoryAmbiguousError",
    "active_job",
    "describe_liveness",
    "displayed_state",
    "iter_records",
    "job",
    "new_run_id",
    "read_record",
    "resolve_runs_directory",
    "validate_run_id",
]
