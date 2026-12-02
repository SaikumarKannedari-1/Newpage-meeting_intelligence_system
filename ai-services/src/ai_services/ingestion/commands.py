"""Expose an explicit single-meeting indexing command without starting background workers."""

import os
import signal
import sqlite3
from dataclasses import asdict
from threading import Event
from uuid import uuid4

import click
from flask import Flask
from langsmith import tracing_context
from sqlalchemy.exc import SQLAlchemyError
from werkzeug.exceptions import BadRequest

from ai_services.ingestion.indexing import TranscriptIndexer, index_meeting
from ai_services.ingestion.worker import IngestionWorker, worker_lock
from ai_services.observability.qa_tracing import annotate, observation


def register_indexing_commands(app: Flask) -> None:
    """Register opt-in writes while keeping app creation and HTTP uploads free of embedding calls."""

    @app.cli.command("index-transcript")
    @click.option("--session-id", required=True, type=click.UUID)
    @click.option("--meeting-id", required=True, type=click.UUID)
    def index_transcript(session_id, meeting_id) -> None:
        """Trace manual indexing and print verified IDs without changing SQLite status."""
        indexer = None
        try:
            indexer = TranscriptIndexer(app.config, app.extensions["milvus"])
            with (
                worker_lock(app.extensions["conversation_store"]),
                observation(
                    "ingestion.meeting",
                    connection=app.extensions["langfuse"],
                    metadata={
                        "tenant_id": app.extensions["conversation_store"].tenant_id,
                        "session_id": str(session_id),
                        "meeting_id": str(meeting_id),
                        "job_attempt_id": str(uuid4()),
                        "manual": True,
                    },
                ),
                tracing_context(enabled=False, parent=False),
            ):
                result = index_meeting(
                    app.extensions["conversation_store"],
                    str(session_id),
                    str(meeting_id),
                    app.config,
                    indexer,
                )
                annotate(
                    ingestion_status="verified",
                    verified=result.verified,
                    chunk_count=len(result.chunk_ids),
                )
            click.echo(app.json.dumps({**asdict(result), "sqlite_status_changed": False}))
        except (ValueError, RuntimeError) as error:
            # Adapter/configuration errors are sanitized at their source, including missing local assets.
            raise click.ClickException(str(error)) from None
        except BadRequest as error:
            raise click.ClickException(error.description) from None
        except (sqlite3.Error, SQLAlchemyError, OSError):
            raise click.ClickException(
                "Meeting source storage is unavailable. Check SQLite and source-file access."
            ) from None
        finally:
            if indexer is not None:
                indexer.close()
            app.extensions["milvus"].close()
            app.extensions["langfuse"].close()

    @app.cli.command("ingestion-worker")
    @click.option(
        "--once",
        is_flag=True,
        help="Recover interrupted jobs, process at most one pending meeting, then exit.",
    )
    @click.option(
        "--poll-interval", type=click.FloatRange(min=0.1, max=10), default=1.0, show_default=True
    )
    def ingestion_worker(once: bool, poll_interval: float) -> None:
        """Run one durable worker with process-owned telemetry and graceful shutdown."""
        worker = None
        stop = Event()
        previous_handler = None

        def stop_worker(signum, frame) -> None:
            """Finish the current bounded job and release the worker lock on termination."""
            stop.set()

        def notify_supervisor() -> None:
            """Notify the parent only after dependencies, process ownership and recovery are ready."""
            descriptor = os.environ.pop("_MEETING_WORKER_READY_FD", None)
            if descriptor is not None:
                try:
                    fd = int(descriptor)
                except ValueError:
                    raise RuntimeError("Invalid internal worker readiness descriptor.") from None
                try:
                    os.write(fd, b"READY\n")
                except OSError:
                    raise RuntimeError(
                        "Backend supervisor readiness pipe is unavailable."
                    ) from None
                finally:
                    os.close(fd)

        try:
            worker = IngestionWorker(
                app.extensions["conversation_store"],
                app.config,
                app.extensions["milvus"],
                telemetry=app.extensions["langfuse"],
            )
            previous_handler = signal.signal(signal.SIGTERM, stop_worker)
            result = worker.run(
                once=once, poll_interval=poll_interval, stop=stop, on_started=notify_supervisor
            )
            if once:
                click.echo(app.json.dumps(result or {"status": "idle"}))
                if result and result["status"] == "failed":
                    raise click.ClickException(
                        "Transcript indexing failed. Read the attachment status for details."
                    )
        except (ValueError, RuntimeError) as error:
            raise click.ClickException(str(error)) from None
        except (sqlite3.Error, SQLAlchemyError, OSError):
            raise click.ClickException(
                "Worker storage is unavailable. Check SQLite and managed source-file access."
            ) from None
        finally:
            if previous_handler is not None:
                signal.signal(signal.SIGTERM, previous_handler)
            if worker is not None:
                worker.close()
            app.extensions["milvus"].close()
            app.extensions["langfuse"].close()
