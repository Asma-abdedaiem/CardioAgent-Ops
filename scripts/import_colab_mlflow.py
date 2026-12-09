import os
import tempfile
import zipfile
from pathlib import Path

import mlflow
import yaml
from mlflow.tracking import MlflowClient


ARCHIVE = Path(os.environ["COLAB_ARCHIVE"])
TRACKING_URI = os.environ["MLFLOW_TRACKING_URI"]
SOURCE_EXPERIMENT_ID = os.environ["SOURCE_EXPERIMENT_ID"]
DEST_EXPERIMENT_NAME = os.environ["DEST_EXPERIMENT_NAME"]

SOURCE_PREFIX = f"results/mlruns/{SOURCE_EXPERIMENT_ID}/"

if not ARCHIVE.is_file():
    raise FileNotFoundError(f"Archive not found: {ARCHIVE}")

mlflow.set_tracking_uri(TRACKING_URI)
client = MlflowClient(tracking_uri=TRACKING_URI)

experiment = client.get_experiment_by_name(DEST_EXPERIMENT_NAME)

if experiment is None:
    raise RuntimeError(
        f"Destination experiment {DEST_EXPERIMENT_NAME!r} does not exist."
    )

destination_experiment_id = experiment.experiment_id

def read_kv_directory(directory):
    """Read MLflow params/tags stored as one file per key."""
    values = {}
    if not directory.is_dir():
        return values

    for file in directory.rglob("*"):
        if file.is_file():
            key = file.relative_to(directory).as_posix()
            values[key] = file.read_text().strip()

    return values


def read_metric_history(directory):
    """Read MLflow metric history files: timestamp value step."""
    metrics = []

    if not directory.is_dir():
        return metrics

    for file in directory.iterdir():
        if not file.is_file():
            continue

        metric_name = file.name

        for line in file.read_text().splitlines():
            parts = line.split()
            if len(parts) != 3:
                raise ValueError(
                    f"Unexpected metric record in {file}: {line!r}"
                )

            timestamp, value, step = parts
            metrics.append(
                (metric_name, int(timestamp), float(value), int(step))
            )

    return metrics


def copy_run_artifacts(source_run_dir, destination_run_id):
    artifact_dir = source_run_dir / "artifacts"

    if artifact_dir.is_dir():
        files = [p for p in artifact_dir.rglob("*") if p.is_file()]
        if files:
            client.log_artifacts(destination_run_id, str(artifact_dir))


with tempfile.TemporaryDirectory(prefix="colab-mlflow-import-") as temp:
    temp = Path(temp)

    with zipfile.ZipFile(ARCHIVE) as archive:
        members = [
            item for item in archive.infolist()
            if item.filename.startswith(SOURCE_PREFIX)
        ]

        if not members:
            raise RuntimeError(
                f"Source experiment not found in ZIP: {SOURCE_PREFIX}"
            )

        for item in members:
            member_path = Path(item.filename)
            if member_path.is_absolute() or ".." in member_path.parts:
                raise RuntimeError(f"Unsafe ZIP path: {item.filename}")

        archive.extractall(temp, members=members)

    source_experiment_dir = (
        temp / "results" / "mlruns" / SOURCE_EXPERIMENT_ID
    )

    experiment_meta_path = source_experiment_dir / "meta.yaml"
    if not experiment_meta_path.is_file():
        raise RuntimeError("Source experiment metadata is missing.")

    source_experiment_meta = yaml.safe_load(
        experiment_meta_path.read_text()
    )

    source_run_dirs = sorted(
        directory
        for directory in source_experiment_dir.iterdir()
        if directory.is_dir() and (directory / "meta.yaml").is_file()
    )

    print("Source experiment:", source_experiment_meta.get("name"))
    print("Source experiment ID:", SOURCE_EXPERIMENT_ID)
    print("Source runs found:", len(source_run_dirs))

    if len(source_run_dirs) != 12:
        raise RuntimeError(
            f"Expected 12 source runs, found {len(source_run_dirs)}. "
            "Stopping before importing anything."
        )

    # Identify runs already imported, allowing safe retries.
    existing_runs = client.search_runs(
        experiment_ids=[destination_experiment_id],
        max_results=1000,
    )

    imported = {
        run.data.tags["source_run_id"]: run.info.run_id
        for run in existing_runs
        if "source_run_id" in run.data.tags
    }

    source_to_destination = dict(imported)
    source_metadata = {}

    for source_run_dir in source_run_dirs:
        source_meta = yaml.safe_load(
            (source_run_dir / "meta.yaml").read_text()
        )

        source_id = source_meta.get("run_id")
        if not source_id:
            raise RuntimeError(
                f"Missing run_id in {source_run_dir / 'meta.yaml'}"
            )

        source_metadata[source_id] = source_meta

        if source_id in imported:
            print("SKIP already imported:", source_meta.get("run_name"))
            continue

        params = read_kv_directory(source_run_dir / "params")
        tags = read_kv_directory(source_run_dir / "tags")
        metric_history = read_metric_history(source_run_dir / "metrics")

        tags.pop("mlflow.parentRunId", None)
        tags.pop("mlflow.runName", None)
        tags["source_run_id"] = source_id
        tags["source_experiment_id"] = SOURCE_EXPERIMENT_ID
        tags["import_source"] = "Colab"

        new_run = client.create_run(
            experiment_id=destination_experiment_id,
            start_time=int(source_meta["start_time"]),
            tags=tags,
            run_name=source_meta.get("run_name", source_id),
        )

        destination_id = new_run.info.run_id
        source_to_destination[source_id] = destination_id

        for key, value in params.items():
            client.log_param(destination_id, key, value)

        for name, timestamp, value, step in metric_history:
            client.log_metric(
                destination_id,
                name,
                value,
                timestamp=timestamp,
                step=step,
            )

        copy_run_artifacts(source_run_dir, destination_id)

        source_status = source_meta.get("status", 3)
        status_map = {
            1: "RUNNING",
            2: "SCHEDULED",
            3: "FINISHED",
            4: "FAILED",
            5: "KILLED",
        }
        status = status_map.get(source_status, "FINISHED")

        if status in ("RUNNING", "SCHEDULED"):
            status = "FINISHED"

        client.set_terminated(
            destination_id,
            status=status,
            end_time=source_meta.get("end_time"),
        )

        print(
            f"IMPORTED: {source_meta.get('run_name')} "
            f"| {len(params)} params "
            f"| {len(metric_history)} metric records"
        )

    # Restore nested parent/child relationships.
    for source_id, source_meta in source_metadata.items():
        parent_id = read_kv_directory(
            next(
                directory for directory in source_run_dirs
                if yaml.safe_load(
                    (directory / "meta.yaml").read_text()
                ).get("run_id") == source_id
            ) / "tags"
        ).get("mlflow.parentRunId")

        if parent_id and parent_id in source_to_destination:
            destination_id = source_to_destination.get(source_id)
            if destination_id:
                client.set_tag(
                    destination_id,
                    "mlflow.parentRunId",
                    source_to_destination[parent_id],
                )

    print("\nImport completed.")
    print("Destination experiment:", DEST_EXPERIMENT_NAME)
    print("Destination experiment ID:", destination_experiment_id)
    print("Source runs:", len(source_run_dirs))
    print("Runs represented in destination:", len(source_to_destination))
