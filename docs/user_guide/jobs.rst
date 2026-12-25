Runs: ids, status records, cancel and notification
==================================================

A simulation can run for hours on a remote machine. RadioSim's job layer
lets you see and control such runs without a server: every run gets a **run
id**, every CLI run keeps a small **status record** outside its run directory,
``radiosim runs`` lists, shows and cancels runs, and a **notification
command** you name runs when a run ends. Nothing runs in the background:
no daemon, no socket, no network.

Run ids
-------

Every ``Simulator.run()`` gives its result a run id, for example
``20261223T101530123Z-7k3m9q2xa4b8c1d0``:

- the first part is the UTC instant the id was made, to the millisecond, so
  ids sort by time;
- the second part is 80 random bits in lower-case Crockford base32, so two
  machines need no coordination (two ids made in the same millisecond collide
  with probability 2\ :sup:`-80`);
- only ``T`` and ``Z`` are upper case, so the id is a safe file name on every
  file system, case-insensitive ones included.

The id is ``SimulationResult.run_id``, the HDF5 root attribute ``run_id``
(schema ``radiosim.visibility`` 8.0.0) and ``result.run_id`` in the summary
JSON. It enters **neither** ``scientific_sha256`` nor ``provenance_sha256``:
two runs of one document from one directory keep both fingerprints, and only
their run ids differ. The id is an identifier, not evidence: an edit to it in a
file is not detected.

The status record
-----------------

Every CLI run (``radiosim --config ...`` and ``radiosim simulate ...``)
writes one JSON file, ``<runs directory>/<run id>.json``, schema
``radiosim.run-record.v1``. The run prints its id and the record's path when it
starts.

The runs directory
^^^^^^^^^^^^^^^^^^

1. ``--runs-dir PATH`` (on ``radiosim`` for a run, on ``radiosim runs`` for
   the commands), else
2. the environment variable ``RADIOSIM_RUNS_DIR``, else
3. ``$XDG_STATE_HOME/radiosim/runs``, else ``~/.local/state/radiosim/runs``,
   on Linux and macOS alike.

Rule 3 is refused when the home directory does not name you unambiguously:
``HOME`` unset or relative, or owned by another user (for example ``sudo``
keeping your ``HOME``). Then give ``--runs-dir`` or ``RADIOSIM_RUNS_DIR``.
Every ``radiosim runs`` command prints the directory it reads and the rule
that chose it.

What a record holds
^^^^^^^^^^^^^^^^^^^

``run_id``; ``state``; ``phase`` (``starting``, ``setup``,
``solving (rime)``, ``solving (mmode)``, ``building result``, ``saving``,
``staging the run directory``, ``publishing``, ``ended``); ``progress``;
``config_path`` (absolute) and ``config_sha256`` (of the file's bytes;
``null`` for ``simulate``, whose ``command_line`` names its inputs);
``command_line``; ``host``, ``pid`` and ``process_start`` (the start time the
operating system records for the pid); ``radiosim_version``; ``started_utc``,
``updated_utc``, ``ended_utc``; ``output_path`` (the run directory, or for
``simulate`` the result file); ``error`` (type and message) on failure;
``cancel_requested_utc``; ``notification`` (its outcome); ``resume`` (what a
resume would read; see below).

States: ``queued`` (the record exists and the run has not yet entered
``Simulator.run()``: there is no scheduler, so this covers only resolving the
configuration), ``running``, ``finished``, ``failed``, ``cancelled``.

The record is replaced whole (temporary file, ``fsync``, rename), so a reader
sees the previous or the next record, never a half-written one.

Progress
^^^^^^^^

The unit is the time step of the run's time grid. The direct-sum (``rime``)
solvers report every finished time step, for point, HEALPix and hybrid skies
and for any ``execution.solver.workers``; ``planned`` is the number of time
steps times the number of sky components (a hybrid run is two passes), and an
internal noise solve (``noise.sky_temperature: run_autocorrelations`` when the
selection lacks the autocorrelations) adds its passes before it starts. The
record is written at most once a second while steps finish, and at once on
every phase or state change.

The ``mmode`` solver reports its phase only (``progress.unit: phase``,
``done`` and ``planned`` ``null``): its loop runs inside the governed m-mode
sources, which carry no progress hook.

Overhead, measured on an M1 Max (2026-12-23, NumPy backend): reporting a time
step costs 43 ns without a job and 315 ns with one, and a record write
0.37 ms (at most one a second). The fastest time step measured on a small run
(two antennas, two channels, five sources; fastest of 14 runs of 3000 steps)
took 3.5 ms, so the job layer adds under 0.05 % to such a solve, and less to
a larger one. Timing whole solves with and without a job did not resolve the
difference: on the shared machine the 14 runs varied between 10 s and 30 s.

A run that crashed
^^^^^^^^^^^^^^^^^^

A crash, ``kill -9`` or a reboot leaves a record that still says ``queued``
or ``running``. ``radiosim runs`` never shows such a record as running: when
the record was written on this machine and no process with its pid **and**
its start time exists (a reused pid has another start time), it is shown as
``stale (running, process gone)`` and matched by ``--state stale``. A record
written on another machine (a shared home directory) is shown as
``running? (on <host>, not checked)``. Readers never rewrite a record.

Commands
--------

.. code-block:: bash

   radiosim runs list                    # every run, oldest first
   radiosim runs list --state running    # repeatable; also: queued, finished,
                                         # failed, cancelled, stale
   radiosim runs show RUN_ID             # one record, readable
   radiosim runs show RUN_ID --json      # the record, plus derived "liveness"
   radiosim runs cancel RUN_ID           # ask the run to stop
   radiosim runs cancel RUN_ID --wait 60 # and wait for it to end

The command is ``runs``; ``radiosim status`` is a different command (a network
reachability check).

Cancelling a run
^^^^^^^^^^^^^^^^

``radiosim runs cancel`` checks that the record's process is the run (same
host, same pid, same start time) and sends it ``SIGTERM``. Ctrl-C in the
run's own terminal does the same. The run then stops at its next cancel point:

- **during a direct-sum solve**, at the next time step, in every worker
  thread; blocks that have not started are dropped and the worker pool is
  joined before the run exits (measured: 0.85 to 1.34 s from the command to
  the exit of the process, on a 4000-step, 300-source, two-antenna run with
  one, two or four workers);
- **during an m-mode solve, setup or sky loading**, at once, in the main
  thread, as Ctrl-C would (measured: 0.67 s with one worker and 0.84 s with
  four, three seconds into an m-mode solve of the test fixture, which has no
  turbulent screen). The m-mode solver's own thread pool (a static turbulent
  ``jones.Z``) finishes the chunks it was given before the exception leaves
  it, so such a run can take longer to stop;
- **while the result is saved and the run directory staged**, the files being
  written are finished and the run stops right before the run directory is
  published.

What is left after a cancel: the record says ``cancelled`` (with
``cancel_requested_utc``) and the process exits with status 130. The run
directory is created only after the solve, in a staging directory beside its
final name; a cancel before then leaves nothing on disk, and a cancel while
it is staged removes the staging directory and never creates the final one.
If that removal fails, the run reports the left-over path. A cancel that
arrives after publication has started lets it finish: the record then says
``finished`` and still carries ``cancel_requested_utc``. ``radiosim
simulate`` writes its one result file atomically: a cancel before the save
starts writes nothing.

Runs on another machine
^^^^^^^^^^^^^^^^^^^^^^^

The record and the process are local to the machine that runs the
simulation. Run the commands there, for example over SSH:

.. code-block:: bash

   ssh compute-node radiosim runs list --state running
   ssh compute-node radiosim runs cancel 20261223T101530123Z-7k3m9q2xa4b8c1d0

``radiosim runs cancel`` refuses a record written on another host.

Finish notification
-------------------

``--notify-command`` names a command to run once when the run ends, in any
state:

.. code-block:: bash

   radiosim --config run.yaml --notify-command "notify-send RadioSim"
   radiosim --config run.yaml --notify-command "$HOME/bin/radiosim-done.sh"

The command line is split like a shell line but run without a shell, with
three arguments appended: the run id, the final state (``finished``,
``failed`` or ``cancelled``) and the path of the record. It runs after the
record has its final state, with standard input closed, and is killed after
30 s. Its outcome (succeeded, failed with its last line of standard error,
timed out, or could not start) is written into the record and printed;
nothing it does changes the run's state or exit status. Nothing is sent
anywhere unless you name a command.

A command covers mail, ``curl`` to a webhook or ``ntfy``, and desktop
notifications through tools you already trust; RadioSim ships no network
sender of its own, which would need credentials and an account on a service.
The option is on the command line, not in the document: where a run reports
is a property of where it is launched, and the document is bound into
``provenance_sha256``.

From Python
-----------

.. code-block:: python

   from radiosim.api import Simulator
   from radiosim.jobs import job

   sim = Simulator.from_yaml("run.yaml")
   with job(runs_dir="runs", notify_command="notify-send RadioSim",
            config_path="run.yaml") as handle:
       result = sim.run()
   assert result.run_id == handle.run_id

``job()`` records one run. Entered on the main thread it installs the
``SIGTERM`` and ``SIGINT`` handlers above for the duration of the block;
``handle.cancel()`` asks for a cancel from another thread. Without a job,
``Simulator.run()`` writes nothing outside the process and only gives the
result its run id.

Resuming a cancelled or crashed run
-----------------------------------

A direct-sum (``rime``) run started with ``--checkpoint-every SECONDS`` keeps
checkpoints of its finished time steps. If it is cancelled, fails, crashes or
is killed, ``radiosim runs resume RUN_ID`` continues it from those checkpoints.
The resumed result is **bit-identical** to an uninterrupted run of the same
document: the same cube bytes, flags, weights and noise arrays, the same
``scientific_sha256`` and ``provenance_sha256``, and the same run id. Only the
timings in ``performance`` differ, and they enter neither fingerprint.

.. code-block:: bash

   radiosim --config run.yaml --checkpoint-every 300   # checkpoint every 5 min
   radiosim runs cancel RUN_ID                         # or a crash, kill -9, ...
   radiosim runs resume RUN_ID                         # continue; same run id

Without ``--checkpoint-every`` no checkpoint is written and ``runs resume``
refuses the run. ``0`` writes one after every block of time steps. The option
is on the command line, not in the document, for the reason given for
``--notify-command``. It changes nothing in the result, and the document is
bound into ``provenance_sha256``. From Python, pass ``checkpoint_every=`` to
``job()`` and resume with ``job(resume=RUN_ID)`` around the same code.

What a checkpoint is
^^^^^^^^^^^^^^^^^^^^

The direct-sum solvers split the time axis into one share per worker
(``execution.solver.workers``) and contract each share in blocks of time
steps, each block one call of the kernel (up to four steps on JAX, one on
Dask, as many as fit on NumPy). A checkpoint is cut only after a whole block,
and holds the finished blocks of every share of every solver pass. A pass is
the point component, the HEALPix component (a hybrid run has both), or the
internal autocorrelation solve of ``noise.sky_temperature:
run_autocorrelations``, which is checkpointed like the others. A resume
restores each share's finished steps and restarts the block grouping where it
stopped. The grouping only depends on where the previous block ended, so the
resumed run makes the same kernel calls, with the same batching of channels
and time steps and the same worker partition, as the uninterrupted run. The
cube is then assembled once, as always. Hybrid summation, ``M`` and ``Q``
(which act inside the block), thermal noise (drawn by counter from time,
channel, antenna pair and product), saving, staging and exports run on that
cube exactly as in an uninterrupted run.

Two run-observed values that enter ``provenance_sha256`` travel with the
checkpoint. One is the rows of the Earth-orientation table the run's reads
touched; the resume adds the rows the interrupted run read. The other is
whether the compiled kernel ran, which ``backend.compilation_used`` records.

A checkpoint is written when a block finishes and the share's last write was at
least ``--checkpoint-every`` seconds ago, and at the end of every share (so a
run that crashes while saving resumes with nothing left to compute). When a
pass stops on an exception, each share's finished blocks that the interval had
not yet written are written before the run ends. Every exception does this
except a refusal of the checkpoint itself, after which nothing is written: a
cancel (``radiosim runs cancel``, ``SIGTERM``, Ctrl-C or ``RunJob.cancel()``),
any other error, and ``KeyboardInterrupt`` or ``SystemExit`` raised in the run.
So a cancel or a failure loses no block that finished before it was observed,
whatever the interval. A block still being computed when the run stops is not
written; the resume computes it again. Once a pass has ended, none of its
shares puts a file in place any more: the check and the move of a finished
file into place hold one lock (the file itself is written outside it, under a
temporary name that is deleted when the move is refused). A worker can
still be running when its pass ends only if a signal handler that is not
RadioSim's raised while the pass waited for its workers; what that worker
finishes afterwards, its unfinished block included, is not saved.

Blocks finished before a failure are kept and a resume reuses them, as it reuses
blocks written at the interval: a failure in one block does not make the blocks
before it wrong. A block that came out wrong without raising (``NaN`` is a
legitimate value for a flagged product, so it is not checked for) is reused just
the same. To compute everything again, start a new run (a new run id) instead of
resuming, and delete ``<runs directory>/<run id>.partial/`` of the old one.

While a run goes on, the record's ``progress.done`` counts the steps handed to
the checkpoint, some of which the interval has not written yet. When the run
stops (a cancel or any exception, a resume included), the job first closes the
checkpoint, so that no share can write after that, then sets ``progress.done``
to the steps the block files hold. A resume sets it the same way when it starts,
from the files that verify, before anything can stop it. So the final record
of a stopped run, and the record of a resume from its start, count exactly the
steps the next resume restores. Steps that finished but could not be written (a
full disk, for example) are not counted. They are named on the terminal, in the
record's ``resume.unsaved_steps`` (shown by ``radiosim runs show``) and in a
note on the Python exception, and the run still ends with its own error and
exit status. If ``KeyboardInterrupt`` or ``SystemExit`` interrupts these last
writes, they stop there, every share not yet written is named the same way, and
the run's own error is kept. A resume moves the previous process's list into its
entry of ``resume.resumes`` (``previous_unsaved_steps``), so a resumed run that
finishes names nothing as unsaved.

The count can differ from what the next resume restores only when no final
record is written:

- The process is killed outright (``kill -9``, the out-of-memory killer, a
  power cut or a reboot). It loses, in each share, the steps since that share's
  last write: at most ``--checkpoint-every`` seconds of work plus the block that
  was being computed. Its last record, written at most once a second, counted
  progress, which may be more or fewer steps than the files hold, until the
  resume corrects it when it starts.
- The final record cannot be written (the runs directory is full or gone); the
  terminal says so.

A checkpoint file changed outside RadioSim makes the resume refuse, so nothing
is restored at all (see below).

Where checkpoints live
^^^^^^^^^^^^^^^^^^^^^^

In ``<runs directory>/<run id>.partial/``, beside the record and never inside
a run directory, so a checkpoint is never mistaken for a result:

- ``identity.json``: the digests of everything that enters the result (below);
- ``p<pass>-s<share>-t<first>-<stop>.rsck``: the finished steps
  ``[first, stop)`` of one share, appended once per write: a header (with the
  payload's SHA-256), the raw bytes of the steps in the result's dtype, and
  last the SHA-256 of every byte before it, header included;
- ``lock``: held with ``flock`` by the one process running the run. The
  operating system releases it when that process ends, even by ``kill -9``.

Every file is written to a temporary sibling, ``fsync``-ed and renamed into
place, so a killed writer leaves the previous files and at most a dot-prefixed
``.tmp`` file. A resume ignores and deletes ``.tmp`` files. A named checkpoint
file that does not verify (magic line; the file's own SHA-256, which covers
every byte of the header and the payload and is checked before either is read;
the header's keys and types; sizes; payload SHA-256; the pass and share named
by every file of a chain; a contiguous chain from the start of its share) can
only have been changed outside RadioSim. It is **refused** (exit status 8, the
message names the file) and never read as data. A changed header field is
refused like a changed payload byte: two of them, the Earth-orientation rows
the interrupted run read and whether its compiled kernel ran, enter
``provenance_sha256``. Checkpoints written in the earlier file layout
(``radiosim.run-checkpoint.v1``) are refused as a mismatch naming
``checkpoint_format`` (exit status 7). To go on from a refused file, move it
away to resume from the steps before it, or delete the directory to
start over. When the run finishes, its checkpoint directory is removed. A
cancelled, failed or refused run keeps it.

Measured on an M1 Max (2026-12-24, NumPy, one worker, 1000 steps of 300
sources on three baselines and three channels, three repetitions): without
checkpoints 3.8 to 5.9 s, with ``--checkpoint-every 60`` 3.9 to 4.9 s (one
file of 577 kB at the end of the share), with ``--checkpoint-every 0`` 4.5
to 6.9 s (502 files, 841 kB in all). Every write is ``fsync``-ed, so
checkpointing after every block costs about a millisecond or more per block.
Choose an interval in minutes for long runs.

What makes a checkpoint this run's
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A resume replays the run's recorded command (the arguments ``radiosim``
parsed) from its recorded working directory, under the same record. Before
anything is resolved, it refuses a configuration file whose bytes differ from
the record's ``config_sha256``. After setup and before the solve, it recomputes
every identity component and refuses the resume, naming each one that differs,
if any does not match: ``resolved_config`` (the resolved document, overrides
included), ``drawn_sky_seeds``, ``configuration_provenance``, ``history``,
``instrument``, ``selection``, ``beam`` (with the loaded files' contents),
``receptors``, ``jones``, ``phase_center``, ``time_grid``, ``frequencies``,
``sky_inputs`` (the solver's input arrays, so a changed network catalogue is
caught), ``backend`` (backend, device, precision, dtype), ``solver``
(simulator, sky representation, workers), ``radiosim_version``,
``radiosim_source`` (the bytes of the imported package's ``.py`` files, so an
edited checkout is caught), ``earth_orientation_table`` and
``checkpoint_format``. Nothing is silently recomputed or reused.

A run with ``sky_model.unseeded_random_sources: draw_and_record`` draws a new
seed on every run, so it cannot be resumed. Give the source a seed.

Refusals and exit statuses
^^^^^^^^^^^^^^^^^^^^^^^^^^

=====  ================================================================
0      resumed and finished
1      the resumed run failed for another reason
2      malformed run id
3      no record of the run
4      the run already finished
5      the run is still running, another process holds its lock, or it
       was recorded on another host (resume it there)
6      no checkpoint: made without ``--checkpoint-every``, stopped before
       its first solve, or made from Python (resume it with
       ``job(resume=...)``)
7      the checkpoint does not belong to this run's inputs: the
       document, the working directory or an identity component differs
8      a checkpoint file is damaged
9      the run's solver has no checkpoints (``execution.simulator: mmode``)
130    the resumed run was cancelled again (it can be resumed again)
=====  ================================================================

Resumable states are ``cancelled``, ``failed`` and a ``queued`` or ``running``
record whose process is gone. A refusal detected inside the replayed run (7
to 9) ends the record ``failed`` and keeps every checkpoint, so you can fix
the cause and resume again. The record's ``resume`` block keeps
``cli_args``, ``working_directory``, ``checkpoint_every_seconds``,
``n_times``, ``time_grid_sha256``, ``partial_dir`` and one entry in
``resumes`` per resume (time, pid, host, the previous state and error).

m-mode
^^^^^^

The ``mmode`` solver has no time-block loop to cut (its loop runs in the
governed m-mode sources). ``--checkpoint-every`` with ``execution.simulator:
mmode`` is refused when the solve starts (exit status 9), and so is a resume.
