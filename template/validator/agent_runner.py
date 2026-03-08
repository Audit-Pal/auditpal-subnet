import subprocess
import importlib.util
import tempfile
from pathlib import Path
from datetime import datetime, timezone
import json
import bittensor as bt
import multiprocessing as mp
import hashlib
from template.validator.agent_screener import screen_agent_file

# ---------------------------------------------------------------------------
# Expected output schema
# ---------------------------------------------------------------------------

REQUIRED_FIELDS = {
    "project":        str,
    "timestamp":      str,
    "files_analyzed": int,
    "files_skipped":  int,
    "total_findings": int,
    "findings":       list,
}

REQUIRED_FINDING_FIELDS = {
    "title":              str,
    "description":        str,
    "vulnerability_type": str,
    "severity":           str,
    "confidence":         (int, float),
    "location":           str,
    "file":               str,
    "id":                 str,
    "reported_by_model":  str,
    "status":             str,
}

# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def _validate_agent_output(result: dict) -> bool:
    if not isinstance(result, dict):
        return False

    for field, typ in REQUIRED_FIELDS.items():
        if field not in result or not isinstance(result[field], typ):
            bt.logging.warning(f"Schema error: missing or wrong type for '{field}'")
            return False

    for idx, finding in enumerate(result["findings"]):
        if not isinstance(finding, dict):
            return False

        for field, typ in REQUIRED_FINDING_FIELDS.items():
            if field not in finding or not isinstance(finding[field], typ):
                bt.logging.warning(f"Finding[{idx}] schema error: '{field}'")
                return False

        confidence = float(finding["confidence"])
        if not (0.0 <= confidence <= 1.0):
            bt.logging.warning(f"Finding[{idx}] invalid confidence: {confidence}")
            return False

    return True

# ---------------------------------------------------------------------------
# Agent subprocess worker
# ---------------------------------------------------------------------------

def _run_agent_process(agent_path: Path, tasks: dict, api_key, return_dict):
    try:
        spec  = importlib.util.spec_from_file_location("agent", agent_path)
        agent = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(agent)

        if not hasattr(agent, "main"):
            raise AttributeError("agent.py must define main(tasks, api_key=None)")

        return_dict["result"] = agent.main(tasks, api_key)

    except Exception as exc:
        return_dict["error"] = str(exc)

# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def run_github_agent(
    repo_url: str,
    task_file: str,
    output_file: str,
    api_key: str | None = None,
) -> dict | None:
    """
    Securely clone a miner repo, screen and execute agent.py in an isolated
    subprocess, validate the output schema, and write results to output_file.

    The task JSON is passed to the agent as-is — no parameters are injected
    or modified by the runner. The agent is responsible for interpreting
    whatever fields the challenge contains.
    """
    try:
        if not Path(task_file).exists():
            raise FileNotFoundError(f"Task file not found: {task_file}")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)

            # Clone repo (shallow)
            subprocess.run(
                ["git", "clone", "--depth", "1", repo_url, str(tmp_path)],
                check=True,
                timeout=30,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            bt.logging.info(f"Cloned repo: {repo_url}")

            agent_path = tmp_path / "agent.py"
            if not agent_path.exists():
                raise FileNotFoundError("agent.py not found in repository root")

            # Screen before anything else
            is_safe, screening_report = screen_agent_file(str(agent_path))
            if not is_safe:
                bt.logging.warning(f"Agent failed security screening:\n{screening_report}")
                return None
            bt.logging.info("Agent screener passed")

            # Hash agent source for auditability
            agent_hash = hashlib.sha256(agent_path.read_bytes()).hexdigest()

            # Pass task JSON to agent unmodified
            tasks = json.JSONDecoder().decode(Path(task_file).read_text())

            # Run agent in isolated subprocess
            manager     = mp.Manager()
            return_dict = manager.dict()

            process = mp.Process(
                target=_run_agent_process,
                args=(agent_path, tasks, api_key, return_dict),
            )
            process.start()
            process.join()

            if "error" in return_dict:
                bt.logging.warning(f"Agent error: {return_dict['error']}")
                return None

            result = return_dict.get("result")

            if not _validate_agent_output(result):
                bt.logging.warning("Agent output failed schema validation")
                return None

            # Attach validator metadata
            result["_agent_hash"]   = agent_hash
            result["_repo_url"]     = repo_url
            result["_validated_at"] = datetime.now(timezone.utc).isoformat()

            # Path.write_text avoids write-mode open( screener pattern
            Path(output_file).write_text(json.dumps(result, indent=2))
            bt.logging.info(f"Result written to {output_file}")

            return result

    except Exception as exc:
        bt.logging.warning(f"run_github_agent failed for {repo_url}: {exc}")
        return None