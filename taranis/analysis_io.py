"""Independent Orbax output streams for analysis."""

import json
import math

import orbax.checkpoint as ocp

from .config import _json_scalar
from .snapshot_io import snapshot_manager_setup


def analysis_manager_setup(params, path, max_to_keep=1000):
    """Create a field or particle output manager using the native snapshot layout."""
    return snapshot_manager_setup(params, str(path), nsnap=max_to_keep)


class OutputStream:
    """Track output deadlines independently of the restart checkpoint index."""

    def __init__(self, manager, interval, start, params):
        if not math.isfinite(interval) or interval <= 0:
            raise ValueError("output interval must be positive and finite")
        self.manager = manager
        self.interval = interval
        self.start = start
        self.deadline_index = 0
        # New MPI ranks can have empty directories after resharding.
        index = max(manager.all_steps(), default=-1) + 1 if params.rank == 0 else None
        self.index = params.comm.bcast(index, root=0) if params.size > 1 else index
        self.last_time = None

    @property
    def deadline(self):
        return self.start + self.deadline_index * self.interval

    def due(self, time, final=False):
        return self.last_time != time and (
            final or time >= self.deadline
        )

    def write(self, payload, metadata):
        metadata = json.loads(json.dumps(metadata, default=_json_scalar))
        time = metadata["t"]
        # The field payload remains readable by load_snapshot and load_slice.
        args = ocp.args.Composite(
            default=ocp.args.StandardSave(payload),
            metadata=ocp.args.JsonSave(metadata),
        )
        self.manager.save(self.index, args=args)
        self.manager.wait_until_finished()
        self.index += 1
        self.last_time = time
        self.deadline_index = max(
            self.deadline_index + 1,
            math.floor((time - self.start) / self.interval) + 1,
        )
