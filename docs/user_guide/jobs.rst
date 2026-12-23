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

For a resume (planned)
----------------------

Resuming a cancelled or crashed run per time block is not part of this
release. The record already holds what it will read: ``config_path`` and
``config_sha256`` (a changed document is refused), ``command_line``,
``radiosim_version``, ``progress``, and ``resume`` with ``n_times``,
``time_grid_sha256`` and ``partial_dir``, the directory beside the record
(``<run id>.partial``) where per-time-block partial results will be kept.
