"""
jobs/job_submitter.py
----------------------
Submit and monitor Databricks Jobs (Workflows) from local Python
using the Databricks SDK WorkspaceClient.

Use this when you want to trigger a pre-configured Databricks Job
(e.g. a feature engineering notebook or wheel task) programmatically
from your local machine.
"""

import time
from databricks.sdk import WorkspaceClient
from databricks.sdk.service import jobs as jobs_api

from config.databricks_config import settings
from utils.logger import logger


class DatabricksJobSubmitter:
    """
    Submit and monitor Databricks Jobs via the SDK.
    """

    def __init__(self):
        self._ws = WorkspaceClient(
            host=settings.workspace_url,
            token=settings.token,
        )

    # ── Run an existing job ───────────────────────────────────────────────────

    def run_job(
        self,
        job_id: int,
        notebook_params: dict | None = None,
        python_params: list[str] | None = None,
        wait: bool = True,
    ) -> int:
        """
        Trigger a run of an existing Databricks Job.

        Parameters
        ----------
        job_id          : the numeric Job ID from the Databricks UI
        notebook_params : key-value pairs passed to a notebook task
        python_params   : list of arguments passed to a Python script task
        wait            : if True, block until the run finishes

        Returns
        -------
        run_id (int)
        """
        logger.info(f"Triggering Databricks Job {job_id} …")

        run = self._ws.jobs.run_now(
            job_id=job_id,
            notebook_params=notebook_params,
            python_params=python_params,
        )
        run_id = run.run_id
        logger.info(f"Run submitted — run_id={run_id}")

        if wait:
            self._wait_for_run(run_id)

        return run_id

    # ── Submit a one-off run (no pre-existing job required) ───────────────────

    def submit_one_time_run(
        self,
        task_name: str,
        notebook_path: str | None = None,
        python_file: str | None = None,
        parameters: dict | None = None,
        cluster_id: str | None = None,
    ) -> int:
        """
        Submit a one-time run without needing a saved Job definition.

        Either `notebook_path` or `python_file` must be provided.
        """
        cluster_id = cluster_id or settings.cluster_id
        task_kwargs = {}

        if notebook_path:
            task_kwargs["notebook_task"] = jobs_api.NotebookTask(
                notebook_path=notebook_path,
                base_parameters=parameters or {},
            )
        elif python_file:
            task_kwargs["spark_python_task"] = jobs_api.SparkPythonTask(
                python_file=python_file,
                parameters=list(parameters.values()) if parameters else [],
            )
        else:
            raise ValueError("Provide either notebook_path or python_file.")

        task = jobs_api.SubmitTask(
            task_key=task_name,
            existing_cluster_id=cluster_id,
            **task_kwargs,
        )

        run = self._ws.jobs.submit(tasks=[task])
        run_id = run.run_id
        logger.info(f"One-time run submitted — run_id={run_id}")
        self._wait_for_run(run_id)
        return run_id

    # ── Wait / poll ───────────────────────────────────────────────────────────

    def _wait_for_run(
        self,
        run_id: int,
        poll_interval_sec: int = 15,
        timeout_sec: int | None = None,
    ) -> None:
        """Poll until the run reaches a terminal state."""
        timeout_sec = timeout_sec or settings.job_timeout_seconds
        elapsed = 0

        while elapsed < timeout_sec:
            run = self._ws.jobs.get_run(run_id=run_id)
            state = run.state
            life_cycle = state.life_cycle_state.value if state.life_cycle_state else "?"
            result = state.result_state.value if state.result_state else "—"

            logger.info(
                f"Run {run_id} | lifecycle={life_cycle} | result={result} "
                f"| elapsed={elapsed}s"
            )

            if life_cycle in ("TERMINATED", "SKIPPED", "INTERNAL_ERROR"):
                if result == "SUCCESS":
                    logger.info(f"✓ Run {run_id} succeeded.")
                else:
                    raise RuntimeError(
                        f"Run {run_id} failed — result_state={result}. "
                        f"Check the Databricks UI for logs."
                    )
                return

            time.sleep(poll_interval_sec)
            elapsed += poll_interval_sec

        raise TimeoutError(
            f"Run {run_id} did not complete within {timeout_sec}s."
        )

    # ── List recent runs ──────────────────────────────────────────────────────

    def list_recent_runs(self, job_id: int, limit: int = 10) -> list[dict]:
        """Return the most recent runs for a job."""
        runs = list(self._ws.jobs.list_runs(job_id=job_id, limit=limit))
        result = []
        for r in runs:
            result.append(
                {
                    "run_id": r.run_id,
                    "status": r.state.life_cycle_state.value
                    if r.state and r.state.life_cycle_state
                    else "?",
                    "result": r.state.result_state.value
                    if r.state and r.state.result_state
                    else "—",
                    "start_time": r.start_time,
                }
            )
        return result
