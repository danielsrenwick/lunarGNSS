"""Synthetic evaluation.EvalResult records for tests that fake the pool.

    ok(3.0, 2.0, 0.5, 20)          a measured design (OUTCOME OK)
    rows_to_results([[g, h, dv, t], ...])
                                   one OK result for each row
    failed(24)                     PROPAGATION_FAILED ("orekit_error")
    bug(24, "Traceback ...")       BUG

The values are synthetic; no simulation runs.
"""
import evaluation
from evaluation import Outcome


def ok(gdop_3sigma, hdop_3sigma, mean_dv, t, **fields):
    """A completed design with these legacy values. fields sets any other
    field of EvalResult (also outcome and reason)."""
    values = dict(gdop_3sigma=float(gdop_3sigma),
                  hdop_3sigma=float(hdop_3sigma), mean_dv=float(mean_dv),
                  gap_fraction=0.0, completed_fraction=1.0)
    values.update(fields)
    outcome = values.pop("outcome", Outcome.OK)
    reason = values.pop("reason", "ok")
    return evaluation.EvalResult(outcome, reason, int(t), **values)


def rows_to_results(rows):
    """One OK result for each [gdop, hdop, dv, t] row."""
    return [ok(*row) for row in rows]


def failed(t, reason="orekit_error", message="JException: synthetic"):
    return evaluation.EvalResult(Outcome.PROPAGATION_FAILED, reason, int(t),
                                 message=message)


def bug(t, message="Traceback: synthetic bug"):
    return evaluation.bug(t, message)
