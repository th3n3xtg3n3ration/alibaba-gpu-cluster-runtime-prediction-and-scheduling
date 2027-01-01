"""
scheduler_simulator.py

Scheduling Policies

Queue-ordering policies used by :class:`MultiNodeClusterSimulator`.

Schedulers Implemented
----------------------
FIFOScheduler
    Baseline First-In-First-Out (arrival order).
SJFScheduler
    Oracle Shortest-Job-First using true job runtime.
SJFPredScheduler
    ML-based SJF using the ``predicted_runtime`` column.
SRFScheduler
    Shortest-Resource-First heuristic on ``num_gpu`` / ``num_cpu``.

Each ``select_job`` receives the pending queue and returns one row.

Used in:
    ``notebooks/05_scheduler_evaluation.ipynb``
"""

from __future__ import annotations

import pandas as pd


__all__ = [
    "SchedulerBase",
    "FIFOScheduler",
    "SJFScheduler",
    "SJFPredScheduler",
    "SRFScheduler",
]


# ============================================================
# Scheduler base class
# ============================================================


class SchedulerBase:
    """Abstract base class for scheduling algorithms."""

    def select_job(self, queue: pd.DataFrame) -> pd.Series:
        """Select the next job from the ready queue.

        Parameters
        ----------
        queue : pd.DataFrame
            Ready queue containing jobs that have arrived and are waiting.

        Returns
        -------
        pd.Series
            The selected job row.
        """
        raise NotImplementedError


# ============================================================
# FIFO scheduler
# ============================================================


class FIFOScheduler(SchedulerBase):
    """First-In-First-Out scheduler, selects the earliest-arrived job."""

    def select_job(self, queue: pd.DataFrame) -> pd.Series:
        return queue.iloc[0]


# ============================================================
# Oracle SJF scheduler
# ============================================================


class SJFScheduler(SchedulerBase):
    """Oracle SJF, selects the job with the smallest true runtime."""

    def select_job(self, queue: pd.DataFrame) -> pd.Series:
        idx = queue["runtime"].idxmin()
        return queue.loc[idx]


# ============================================================
# ML-based SJF scheduler, SJF-Pred
# ============================================================


class SJFPredScheduler(SchedulerBase):
    """
    SJF-Pred, selects the job with the smallest ML-predicted runtime.

    Requires column ``predicted_runtime`` in the ready queue.
    """

    def select_job(self, queue: pd.DataFrame) -> pd.Series:
        idx = queue["predicted_runtime"].idxmin()
        return queue.loc[idx]


# ============================================================
# Greedy resource heuristic, SRF
# ============================================================


class SRFScheduler(SchedulerBase):
    """
    Smallest Resource First, selects the job with the smallest resource demand.
    
    Acts as a greedy heuristic baseline. It mimics a simple rule-based approach 
    that ignores runtime and just clears small jobs (based on GPU demand) first.
    """

    def select_job(self, queue: pd.DataFrame) -> pd.Series:
        # Check which column name is used for GPU demand
        gpu_col = "num_gpu" if "num_gpu" in queue.columns else "gpu_demand"
        
        if gpu_col in queue.columns:
            # idxmin() returns the first minimum, so ties break in arrival order
            idx = queue[gpu_col].idxmin()
            return queue.loc[idx]
            
        # Fallback to FIFO if no resource columns exist
        return queue.iloc[0]
