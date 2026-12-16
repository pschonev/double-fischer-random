"""GitHub implementation of the work store: claims are refs, results are pull requests."""

import base64
import logging
import os
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path

import msgspec
import niquests as requests

from dfrc_analysis.analysis.packing import chunk_label, chunk_numbers
from dfrc_analysis.runs.layout import RESULTS_DIR, RUNS_DIR, utc_now
from dfrc_analysis.runs.manifest import RunManifest, decode_manifest
from dfrc_analysis.runs.store import (
    CLAIMS_DIR,
    RESULTS_BRANCH_PREFIX,
    Claim,
    WorkStore,
    branch_name,
    claim_name,
    parse_claim_ref,
    stale_claims,
)

logger = logging.getLogger(__name__)

API_URL = "https://api.github.com"
API_VERSION = "2022-11-28"
USER_AGENT = "dfrc-worker"
JSON_ACCEPT = "application/vnd.github+json"
RAW_ACCEPT = "application/vnd.github.raw+json"
TIMEOUT_SECONDS = 30
PER_PAGE = 100
MAIN_BRANCH = "main"
TOKEN_VARIABLE = "GITHUB_TOKEN"  # noqa: S105
REPO_VARIABLE = "REPO"
FILE_MODE = "100644"
HTTP_UNPROCESSABLE = 422
HTTP_NOT_FOUND = 404
ALREADY_EXISTS = "Reference already exists"

Query = dict[str, str | int]


class Obj(msgspec.Struct):
    """Any GitHub object that is only needed for its sha."""

    sha: str


class Ref(msgspec.Struct):
    """A git ref and the object it points to."""

    ref: str
    object: Obj


class Commit(msgspec.Struct):
    """A git commit: its message and tree."""

    message: str
    tree: Obj


class TreeEntry(msgspec.Struct):
    """One entry of a git tree."""

    path: str
    sha: str


class Tree(msgspec.Struct):
    """A git tree, not recursive."""

    sha: str
    tree: list[TreeEntry]


class PullHead(msgspec.Struct):
    """The branch a pull request comes from."""

    ref: str


class Pull(msgspec.Struct):
    """A pull request."""

    html_url: str
    head: PullHead


def claim_message(worker_id: str) -> str:
    """Commit message of a claim or heartbeat: worker id (no spaces) and UTC time."""
    return f"{worker_id} {utc_now()}"


def parse_claim_message(message: str) -> tuple[str, datetime]:
    """(worker id, time) from a claim or heartbeat commit message."""
    worker, _, stamp = message.strip().partition(" ")
    return worker, datetime.fromisoformat(stamp)


def is_already_exists(response: requests.Response) -> bool:
    """Whether a ref creation failed because the ref exists."""
    return response.status_code == HTTP_UNPROCESSABLE and ALREADY_EXISTS in (
        response.text or ""
    )


@dataclass(frozen=True)
class GitHubStore(WorkStore):
    """Work store on the GitHub REST API (no git binary); the token is never logged."""

    token: str = field(repr=False)
    repo: str

    def _send(
        self,
        method: str,
        path: str,
        *,
        json: object = None,
        params: Query | None = None,
        accept: str = JSON_ACCEPT,
        check: bool = True,
    ) -> requests.Response:
        response = requests.request(
            method,
            f"{API_URL}/repos/{self.repo}{path}",
            headers={
                "Authorization": f"Bearer {self.token}",
                "Accept": accept,
                "X-GitHub-Api-Version": API_VERSION,
                "User-Agent": USER_AGENT,
            },
            json=json,
            params=params,
            timeout=TIMEOUT_SECONDS,
        )
        if check:
            response.raise_for_status()
        return response

    def _get[T](self, path: str, kind: type[T], params: Query | None = None) -> T:
        response = self._send("GET", path, params=params)
        return msgspec.json.decode(response.content, type=kind)

    def _post[T](self, path: str, body: object, kind: type[T]) -> T:
        response = self._send("POST", path, json=body)
        return msgspec.json.decode(response.content, type=kind)

    def manifest(self, run: str) -> RunManifest:
        response = self._send(
            "GET",
            f"/contents/{RUNS_DIR.name}/{run}.toml",
            params={"ref": MAIN_BRANCH},
            accept=RAW_ACCEPT,
        )
        return decode_manifest(response.content, run)

    def finished_chunks(self, run: str) -> set[int]:
        """Chunks that have result files in `main`."""
        root = self._get(f"/git/trees/{MAIN_BRANCH}", Tree)
        results = next((e for e in root.tree if e.path == RESULTS_DIR.name), None)
        if results is None:
            return set()
        listing = self._get(f"/git/trees/{results.sha}", Tree)
        return chunk_numbers((e.path for e in listing.tree), run)

    def claim_refs(self, run: str | None = None) -> list[Ref]:
        """Claim refs of one run, or of all runs."""
        scope = "" if run is None else f"{run}/"
        return self._get(
            f"/git/matching-refs/{CLAIMS_DIR}/{scope}",
            list[Ref],
            {"per_page": PER_PAGE},
        )

    def claimed_chunks(self, run: str) -> set[int]:
        """Chunks with a claim ref."""
        return {parse_claim_ref(ref.ref)[1] for ref in self.claim_refs(run)}

    def in_flight_chunks(self) -> set[tuple[str, int]]:
        """(run, chunk) of every open result pull request."""
        found: set[tuple[str, int]] = set()
        prefix = f"{RESULTS_BRANCH_PREFIX}/"
        page = 1
        while True:
            query: Query = {
                "state": "open",
                "base": MAIN_BRANCH,
                "per_page": PER_PAGE,
                "page": page,
            }
            pulls = self._get("/pulls", list[Pull], query)
            for pull in pulls:
                run, _, label = pull.head.ref.removeprefix(prefix).rpartition("/")
                if pull.head.ref.startswith(prefix) and label.isdigit():
                    found.add((run, int(label)))
            if len(pulls) < PER_PAGE:
                return found
            page += 1

    def open_chunks(self, run: str, n_chunks: int) -> list[int]:
        busy = self.finished_chunks(run) | self.claimed_chunks(run)
        busy |= {c for r, c in self.in_flight_chunks() if r == run}
        return [c for c in range(n_chunks) if c not in busy]

    def list_claims(self, run: str | None = None) -> list[Claim]:
        """Claims (of one run, or all) with worker and last heartbeat, read from the claim commits."""
        claims = []
        for ref in self.claim_refs(run):
            claim_run, chunk = parse_claim_ref(ref.ref)
            commit = self._get(f"/git/commits/{ref.object.sha}", Commit)
            worker, heartbeat = parse_claim_message(commit.message)
            claims.append(Claim(claim_run, chunk, worker, heartbeat))
        return claims

    def _main_head_and_tree(self) -> tuple[str, str]:
        head = self._get(f"/git/ref/heads/{MAIN_BRANCH}", Ref).object.sha
        return head, self._get(f"/git/commits/{head}", Commit).tree.sha

    def claim(self, run: str, chunk: int, worker_id: str) -> bool:
        _, tree = self._main_head_and_tree()
        commit = self._post(
            "/git/commits",
            {"message": claim_message(worker_id), "tree": tree, "parents": []},
            Obj,
        )
        response = self._send(
            "POST",
            "/git/refs",
            json={"ref": f"refs/{claim_name(run, chunk)}", "sha": commit.sha},
            check=False,
        )
        if is_already_exists(response):
            return False
        response.raise_for_status()
        return True

    def heartbeat(self, run: str, chunk: int) -> None:
        name = claim_name(run, chunk)
        previous_sha = self._get(f"/git/ref/{name}", Ref).object.sha
        previous = self._get(f"/git/commits/{previous_sha}", Commit)
        worker, _ = parse_claim_message(previous.message)
        commit = self._post(
            "/git/commits",
            {
                "message": claim_message(worker),
                "tree": previous.tree.sha,
                "parents": [previous_sha],
            },
            Obj,
        )
        self._send(
            "PATCH",
            f"/git/refs/{name}",
            json={"sha": commit.sha, "force": True},
        )

    def publish(self, run: str, chunk: int, files: Sequence[Path], note: str) -> str:
        entries = [
            {
                "path": f"{RESULTS_DIR.name}/{path.name}",
                "mode": FILE_MODE,
                "type": "blob",
                "sha": self._post(
                    "/git/blobs",
                    {
                        "content": base64.b64encode(path.read_bytes()).decode(),
                        "encoding": "base64",
                    },
                    Obj,
                ).sha,
            }
            for path in files
        ]
        head, base = self._main_head_and_tree()
        tree = self._post("/git/trees", {"base_tree": base, "tree": entries}, Obj)
        title = f"results: {run} chunk {chunk_label(chunk)}"
        commit = self._post(
            "/git/commits",
            {"message": title, "tree": tree.sha, "parents": [head]},
            Obj,
        )
        branch = branch_name(run, chunk)
        self._point_branch_at(branch, commit.sha)
        pull = self._post(
            "/pulls",
            {"title": title, "head": branch, "base": MAIN_BRANCH, "body": note},
            Pull,
        )
        return pull.html_url

    def _point_branch_at(self, branch: str, sha: str) -> None:
        """Create the branch, or force it to `sha` when an earlier attempt left it behind."""
        response = self._send(
            "POST",
            "/git/refs",
            json={"ref": f"refs/heads/{branch}", "sha": sha},
            check=False,
        )
        if is_already_exists(response):
            self._send(
                "PATCH",
                f"/git/refs/heads/{branch}",
                json={"sha": sha, "force": True},
            )
            return
        response.raise_for_status()

    def release(self, run: str, chunk: int) -> None:
        response = self._send(
            "DELETE",
            f"/git/refs/{claim_name(run, chunk)}",
            check=False,
        )
        if response.status_code in {HTTP_NOT_FOUND, HTTP_UNPROCESSABLE}:
            logger.info("Claim %s/%s was already gone", run, chunk_label(chunk))
            return
        response.raise_for_status()


def github_store_from_env() -> GitHubStore:
    """Store for the repository in `REPO` (owner/name), authenticated by `GITHUB_TOKEN`."""
    token, repo = os.environ.get(TOKEN_VARIABLE), os.environ.get(REPO_VARIABLE)
    if not token or not repo:
        raise ValueError(f"set {TOKEN_VARIABLE} and {REPO_VARIABLE} (owner/name)")
    return GitHubStore(token, repo)


def optional_github_store() -> GitHubStore | None:
    """The store from the environment, or None when no token or repo is set."""
    if not os.environ.get(TOKEN_VARIABLE) or not os.environ.get(REPO_VARIABLE):
        return None
    return github_store_from_env()


def cleanup_stale_claims(
    store: GitHubStore,
    max_age: timedelta,
    now: datetime | None = None,
) -> list[Claim]:
    """Delete claims older than `max_age` unless their chunk has an open result PR; return the deleted ones."""
    in_flight = store.in_flight_chunks()
    stale = stale_claims(store.list_claims(), now or datetime.now(UTC), max_age)
    deleted = [c for c in stale if (c.run, c.chunk) not in in_flight]
    for claim in deleted:
        store.release(claim.run, claim.chunk)
        logger.info(
            "Deleted stale claim %s chunk %s (%s)",
            claim.run,
            chunk_label(claim.chunk),
            claim.worker,
        )
    return deleted
