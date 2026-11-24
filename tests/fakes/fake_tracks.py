"""Fakes of the ports of simulation.py, for tests of the pure loop.

    log = []
    track = ScriptedTrack(pos, vel, log=log, name=0)   # pos, vel: (T, 3)
    rotations = FixedRotations(R, log=log)              # R: (T, 3, 3)
    simulation.propagate_constellation([track], T, rotations, 1.0, 8)
    log  ->  [("advance", 0, 0, 7), ("advance", 0, 8, 15), ...,
              ("matrices", )]

ScriptedTrack.advance(first, last) gives the scripted rows first..last.
fail_at=(n, error) makes the advance call number n (0 for the first call
of this track) raise `error` instead. FixedRotations.matrices() gives the
scripted matrices, or raises `error` if one is given. Both append each
call to the shared list `log`, so a test sees the order of the calls of
all the tracks.

There is no orbit model here: the tests give the positions.
"""
import numpy as np


class ScriptedTrack(object):
    def __init__(self, positions, velocities=None, *, initial_sma=7.0e6,
                 fail_at=None, log=None, name=None):
        self.positions = np.asarray(positions, dtype=float)
        if velocities is None:
            velocities = np.zeros_like(self.positions)
        self.velocities = np.asarray(velocities, dtype=float)
        self.initial_sma = initial_sma
        self.fail_at = fail_at
        self.log = [] if log is None else log
        self.name = name
        self.calls = 0

    def advance(self, first, last):
        call = self.calls
        self.calls += 1
        self.log.append(("advance", self.name, first, last))
        if self.fail_at is not None and self.fail_at[0] == call:
            raise self.fail_at[1]
        return (self.positions[first:last + 1].copy(),
                self.velocities[first:last + 1].copy())


class FixedRotations(object):
    def __init__(self, matrices=None, *, n_dates=None, error=None,
                 log=None):
        if matrices is None:
            matrices = np.broadcast_to(np.eye(3), (n_dates, 3, 3))
        self.value = np.asarray(matrices, dtype=float)
        self.error = error
        self.log = [] if log is None else log

    def matrices(self):
        self.log.append(("matrices", ))
        if self.error is not None:
            raise self.error
        return self.value


def circle(n_dates, radius, phase=0.0, step=0.1):
    """Positions and velocities (T, 3) on a circle of `radius` in the x-y
    plane: synthetic data with a known radius at each sample."""
    angle = phase + step * np.arange(n_dates)
    pos = np.stack([radius * np.cos(angle), radius * np.sin(angle),
                    np.zeros(n_dates)], -1)
    vel = np.stack([-np.sin(angle), np.cos(angle), np.zeros(n_dates)], -1)
    return pos, vel
