"""Private project organization for the mission console.

Projects hold personal references, notes, plans and activity summaries. Saving
them never executes a tool or changes a job, report or review decision.
"""
from __future__ import annotations

import hashlib
import os
import sqlite3
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Any, Literal
from uuid import uuid4

from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError, model_validator

from astrograph.integrations.upload_report import UploadReportJobStore

SPACE_PATH = "/v1/platform/mission/spaces"
MAX_JOBS = 200
MAX_REVISION = 2**53 - 1
JobId = Annotated[str, StringConstraints(pattern=r"^JOB-[A-F0-9]{24}$")]
EvidenceId = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=256)]
EntryId = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_-]{1,80}$")]
ToolKind = Literal["job.diagnostics", "review.status", "graph.search", "report.evidence", "report.gaps"]
PluginId = Annotated[str, StringConstraints(pattern=r"^[a-f0-9]{32}$")]


class ProjectEntry(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)
    id: EntryId


class Clip(ProjectEntry):
    """A user-saved excerpt, never evaluated as an authorized finding."""

    job_id: JobId
    question: str = Field(min_length=1, max_length=700)
    answer: str = Field(min_length=1, max_length=12000)
    evidence_ids: list[EvidenceId] = Field(max_length=100)
    source: str = Field(min_length=1, max_length=120)


class ProjectPlugin(ProjectEntry):
    """A named configuration of a client adapter. No executable or network targets."""

    id: PluginId
    name: str = Field(min_length=1, max_length=48)
    kind: ToolKind
    keyword: str = Field(max_length=100)
    enabled: bool

    @model_validator(mode="after")
    def valid_parameter(self) -> ProjectPlugin:
        if (self.kind == "graph.search") != bool(self.keyword):
            raise ValueError("Only graph searches take a keyword")
        return self


class StepBasis(BaseModel):
    """Saved by the operator. These annotations are not trusted model receipts."""

    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)
    job_id: JobId
    reason: str = Field(min_length=1, max_length=300)
    evidence_ids: list[EvidenceId] = Field(min_length=1, max_length=6)


class WorkflowStep(ProjectEntry):
    title: str = Field(min_length=1, max_length=100)
    kind: ToolKind | Literal["manual", "gate", "collaboration", "report", "assistant", "canvas", "upload"]
    job_id: JobId | Literal[""]
    keyword: str = Field(max_length=100)
    done: bool


class SuggestedStep(WorkflowStep):
    basis: StepBasis


class PluginStep(WorkflowStep):
    plugin_id: PluginId


class Workflow(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)
    goal: str = Field(min_length=1, max_length=700)
    steps: list[WorkflowStep | SuggestedStep | PluginStep] = Field(min_length=1, max_length=24)


class ProjectCard(ProjectEntry):
    title: str = Field(min_length=1, max_length=100)
    body: str = Field(min_length=1, max_length=4000)
    kind: Literal["observation", "hypothesis", "check", "note"]
    lane: Literal["inbox", "checking", "archived"]
    pinned: bool
    job_id: JobId | Literal[""]
    evidence_ids: list[EvidenceId] = Field(max_length=100)


class ToolRun(ProjectEntry):
    """Personal history can outlive its original workflow step."""

    step_id: EntryId
    kind: ToolKind
    job_id: JobId | Literal[""]
    keyword: str = Field(max_length=100)
    ok: bool
    summary: str = Field(min_length=1, max_length=2000)
    at: str = Field(min_length=1, max_length=48)


class PluginRun(ToolRun):
    # Keep the actual name at execution time, even after a rename or deletion.
    plugin_name: str = Field(min_length=1, max_length=48)


class NewSpace(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    name: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=64)]


class SpaceUpdate(NewSpace):
    revision: int = Field(ge=1, le=MAX_REVISION)
    note: str = Field(max_length=8000)
    job_ids: list[JobId] = Field(max_length=MAX_JOBS)
    clips: list[Clip] = Field(max_length=80)
    workflow: Workflow | None = None
    cards: list[ProjectCard] = Field(default_factory=list, max_length=100)
    plugins: list[ProjectPlugin] = Field(default_factory=list, max_length=24)
    runs: list[ToolRun | PluginRun] = Field(default_factory=list, max_length=40)

    @model_validator(mode="after")
    def check_links(self) -> SpaceUpdate:
        jobs = set(self.job_ids)
        steps = self.workflow.steps if self.workflow else []
        if len(jobs) != len(self.job_ids):
            raise ValueError("Duplicate job reference")
        if len({p.id for p in self.plugins}) != len(self.plugins) or len(
            {p.name.casefold() for p in self.plugins}
        ) != len(self.plugins):
            raise ValueError("Duplicate plugin configuration")
        for step in steps:
            if isinstance(step, SuggestedStep):
                basis = step.basis
                if basis.job_id not in jobs or (step.job_id and step.job_id != basis.job_id):
                    raise ValueError("Suggestion source outside the selected job")
                if len(set(basis.evidence_ids)) != len(basis.evidence_ids):
                    raise ValueError("Duplicate source")
        for entries in (self.clips, steps, self.cards, self.runs):
            if len({entry.id for entry in entries}) != len(entries):
                raise ValueError("Duplicate project entry")
            if any(entry.job_id and entry.job_id not in jobs for entry in entries):
                raise ValueError("Job outside this project")
        for entry in (*self.clips, *self.cards):
            ids = entry.evidence_ids
            if ids and (not entry.job_id or len(set(ids)) != len(ids)):
                raise ValueError("Invalid evidence reference")
        if any(item.kind == "graph.search" and item.job_id for item in (*steps, *self.runs)):
            raise ValueError("Graph searches cannot target a job")
        return self


class Space(SpaceUpdate):
    id: str
    updated_at: str

    @model_validator(mode="after")
    def check_bound_plugins(self) -> Space:
        # Only the merged row (not the partial PUT) has the full registry and plan.
        plugins = {p.id: p for p in self.plugins}
        for step in self.workflow.steps if self.workflow else []:
            if isinstance(step, PluginStep):
                p = plugins.get(step.plugin_id)
                if not p or p.kind != step.kind or p.keyword != step.keyword:
                    raise ValueError("Plugin binding changed")
        return self


def _owner(request: Request) -> str:
    identity = request.state.auth_identity
    # Account logins must survive session rotation. Separate bearer tokens may
    # share a display subject, including the default 'token-user'.
    if identity.mode == "bearer":
        token = request.headers["authorization"].partition(" ")[2]
        fingerprint = hashlib.sha256((identity.subject + "\0" + token).encode()).hexdigest()
        return "bearer:" + fingerprint
    if identity.mode == "accounts":
        return "accounts:" + identity.subject
    # These two modes lack individual logins. Each has its own shared workspace.
    return identity.mode + ":shared"


def _check_write(request: Request) -> None:
    origin = request.headers.get("origin")
    if (
        (origin is not None and origin != f"{request.url.scheme}://{request.url.netloc}")
        or request.headers.get("sec-fetch-site") in {"cross-site", "same-site"}
    ):
        raise HTTPException(403, "请在当前站点修改项目。")
    content_type = request.headers.get("content-type", "").partition(";")[0].strip().lower()
    if request.method != "DELETE" and content_type != "application/json":
        raise HTTPException(415, "请使用 JSON 提交项目。")


@contextmanager
def _database(root: Path, *, write: bool = False) -> Iterator[sqlite3.Connection]:
    root.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(root / "mission_spaces.sqlite3", timeout=10)) as db, db:
        db.execute("""CREATE TABLE IF NOT EXISTS spaces (
            owner TEXT NOT NULL, id TEXT NOT NULL, updated_at TEXT NOT NULL, payload TEXT NOT NULL,
            PRIMARY KEY (owner, id)
        )""")
        # Lock before checking the revision, including across worker processes.
        if write:
            db.execute("BEGIN IMMEDIATE")
        yield db


def _current(db: sqlite3.Connection, owner: str, space_id: str, revision: int | None = None) -> Space:
    row = db.execute("SELECT payload FROM spaces WHERE owner=? AND id=?", (owner, space_id)).fetchone()
    if row is None:
        raise HTTPException(404, "未找到该项目。")
    current = Space.model_validate_json(row[0])
    if revision is not None and current.revision != revision:
        raise HTTPException(409, "项目已在其他页面更新，请刷新后再操作。")
    return current


def project_job_ids(root: Path, request: Request, space_id: str, revision: int | None = None) -> set[str]:
    with _database(root) as db:
        space = _current(db, _owner(request), space_id, revision)
    return set(space.job_ids)


def mission_space_router(get_jobs: Callable[[], UploadReportJobStore]) -> APIRouter:
    router = APIRouter(prefix=SPACE_PATH)
    root = Path(
        os.environ.get("ASTROGRAPH_PLATFORM_ROOT") or (Path.home() / ".astrograph" / "platform")
    ).expanduser().resolve()

    @router.get("")
    def list_spaces(request: Request) -> dict[str, list[Space]]:
        with _database(root) as db:
            rows = db.execute(
                "SELECT payload FROM spaces WHERE owner=? ORDER BY updated_at DESC, id",
                (_owner(request),),
            )
            return {"spaces": [Space.model_validate_json(row[0]) for row in rows]}

    @router.get("/{space_id}/revision")
    def current_revision(request: Request, space_id: str) -> dict[str, int]:
        with _database(root) as db:
            return {"revision": _current(db, _owner(request), space_id).revision}

    @router.get("/{space_id}/overview")
    def space_overview(request: Request, space_id: str) -> dict[str, Any]:
        ids = project_job_ids(root, request, space_id)
        return get_jobs().overview(limit=MAX_JOBS, job_ids=ids)

    @router.post("", status_code=201)
    def create_space(request: Request, body: NewSpace) -> Space:
        _check_write(request)
        with _database(root, write=True) as db:
            result = Space(
                id=str(uuid4()), name=body.name, revision=1, note="", job_ids=[], clips=[],
                updated_at=datetime.now(timezone.utc).isoformat(),
            )
            db.execute(
                "INSERT INTO spaces (owner,id,updated_at,payload) VALUES (?,?,?,?)",
                (_owner(request), result.id, result.updated_at, result.model_dump_json()),
            )
            return result

    @router.put("/{space_id}")
    def update_space(request: Request, space_id: str, body: SpaceUpdate) -> Space:
        _check_write(request)
        owner = _owner(request)
        with _database(root, write=True) as db:
            current = _current(db, owner, space_id, body.revision)
            # An old job may have been archived elsewhere. Allow the operator to
            # edit the note or detach that link without reading the missing file.
            additions = set(body.job_ids).difference(current.job_ids)
            if additions:
                jobs = get_jobs()
                for job_id in additions:
                    try:
                        metadata = jobs.get(job_id)
                        valid = isinstance(metadata, dict) and metadata.get("job_id") == job_id
                    except (KeyError, ValueError, OSError):
                        valid = False
                    if not valid:
                        raise HTTPException(422, "无法关联该任务，请从任务档案重新选择。")
            # Preserve fields that older clients cannot display. Recheck links on
            # the merged project within the same revision-guarded transaction.
            changes = {key: getattr(body, key) for key in body.model_fields_set}
            changes.update(revision=current.revision + 1, updated_at=datetime.now(timezone.utc).isoformat())
            try:
                result = Space.model_validate(dict(current) | changes)
            except ValidationError as exc:
                raise HTTPException(409, "计划、插件或任务仍有关联，请刷新项目并检查绑定。") from exc
            db.execute(
                "UPDATE spaces SET updated_at=?,payload=? WHERE owner=? AND id=?",
                (result.updated_at, result.model_dump_json(), owner, space_id),
            )
            return result

    @router.delete("/{space_id}", status_code=204, response_model=None)
    def delete_space(request: Request, space_id: str, revision: int = Query(ge=1, le=MAX_REVISION)) -> None:
        _check_write(request)
        owner = _owner(request)
        with _database(root, write=True) as db:
            _current(db, owner, space_id, revision)
            db.execute("DELETE FROM spaces WHERE owner=? AND id=?", (owner, space_id))

    return router
