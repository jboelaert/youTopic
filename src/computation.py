"""
Threading + progress pattern for heavy computations.

Usage:
    job_id = start_job(session_state, fn, *args, label="Computing...", **kwargs)
    # In a polling loop:
    status = get_job_status(session_state, job_id)
    if status["done"]:
        result = status["result"]   # or status["error"]
"""
from __future__ import annotations

import threading
import traceback
import uuid
from typing import Any, Callable

# Key in st.session_state that holds all job dicts
_JOBS_KEY = "_computation_jobs"


def _jobs(session_state) -> dict:
    if _JOBS_KEY not in session_state:
        session_state[_JOBS_KEY] = {}
    return session_state[_JOBS_KEY]


def start_job(
    session_state,
    fn: Callable,
    *args,
    label: str = "Computing…",
    **kwargs,
) -> str:
    """
    Spawn a background thread for *fn(*args, **kwargs)*.

    Returns a job_id string. The caller can pass a *progress_cb* keyword
    argument to *fn* if the function supports it:
        progress_cb(fraction: float, message: str = "")
    """
    job_id = str(uuid.uuid4())
    job: dict[str, Any] = {
        "id": job_id,
        "label": label,
        "done": False,
        "cancelled": False,
        "progress": 0.0,
        "progress_msg": label,
        "result": None,
        "error": None,
    }
    _jobs(session_state)[job_id] = job

    def _progress_cb(fraction: float, message: str = "") -> bool:
        """Update progress. Returns False if the job has been cancelled."""
        job["progress"] = max(0.0, min(1.0, fraction))
        if message:
            job["progress_msg"] = message
        return not job["cancelled"]

    def _run():
        try:
            # Inject progress_cb if the function accepts it
            import inspect
            sig = inspect.signature(fn)
            if "progress_cb" in sig.parameters:
                kwargs["progress_cb"] = _progress_cb
            result = fn(*args, **kwargs)
            job["result"] = result
        except RuntimeError as exc:
            if job["cancelled"] and str(exc) == "Job cancelled.":
                pass  # clean cancellation — no error to show
            else:
                job["error"] = traceback.format_exc()
        except Exception:
            job["error"] = traceback.format_exc()
        finally:
            job["done"] = True
            job["progress"] = 1.0

    t = threading.Thread(target=_run, daemon=True)
    t.start()
    return job_id


def get_job_status(session_state, job_id: str) -> dict:
    """Return the job dict (or a sentinel if not found)."""
    return _jobs(session_state).get(
        job_id,
        {"done": True, "error": "Job not found", "result": None, "progress": 0.0},
    )


def cancel_job(session_state, job_id: str) -> None:
    """Signal the job to cancel (cooperative cancellation via progress_cb)."""
    job = _jobs(session_state).get(job_id)
    if job:
        job["cancelled"] = True


def clear_job(session_state, job_id: str) -> None:
    """Remove a finished job from the session state."""
    _jobs(session_state).pop(job_id, None)


def clear_done_jobs(session_state) -> None:
    """Remove all completed jobs."""
    jobs = _jobs(session_state)
    done = [jid for jid, j in jobs.items() if j["done"]]
    for jid in done:
        jobs.pop(jid)
