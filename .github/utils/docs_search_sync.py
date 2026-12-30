"""
This script syncs the Haystack docs HTML files to the deepset workspace for search indexing.

It is used in the docs_search_sync.yml workflow.

1. Collects all HTML files from the docs and reference directories for the stable Haystack version.
    - With DOCS_SEARCH_PAST_VERSIONS=true, also for the past versions that the docs site shows.
2. Uploads the HTML files that are new or whose content changed to the deepset workspace.
    - A hash of the page content is stored as file metadata and compared with the build on the next run.
3. Deletes the HTML files that are no longer part of the build from the deepset workspace.
    - Only a small number of deletions is expected, unless a whole version left the docs site.
    - In case MAX_DELETIONS_SAFETY_LIMIT is exceeded, we block the deletion.
4. Checks that the indexes listed in DEEPSET_INDEXES_DOCS_SEARCH processed the files.

With DOCS_SEARCH_ARCHIVE_VERSION, the script syncs one version that the docs site no longer shows, such as 2.31,
and leaves all other files alone. The build has to contain that version (see DOCS_ARCHIVE_VERSION in
docusaurus.config.js). A regular run never touches the files of an archived version.
"""

import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import requests
from deepset_cloud_sdk.workflows.sync_client.files import DeepsetCloudFile, WriteMode, list_files, upload_texts

DEEPSET_WORKSPACE_DOCS_SEARCH = os.environ["DEEPSET_WORKSPACE_DOCS_SEARCH"]
DEEPSET_API_KEY_DOCS_SEARCH = os.environ["DEEPSET_API_KEY_DOCS_SEARCH"]
# Comma-separated names of the indexes to check after the sync. No check if empty.
DEEPSET_INDEXES_DOCS_SEARCH = os.environ.get("DEEPSET_INDEXES_DOCS_SEARCH", "")
# Whether to sync the past versions that the docs site shows, in addition to the stable version.
DOCS_SEARCH_PAST_VERSIONS = os.environ.get("DOCS_SEARCH_PAST_VERSIONS", "").lower() == "true"
# A version that the docs site no longer shows. If set, only this version is synced.
DOCS_SEARCH_ARCHIVE_VERSION = os.environ.get("DOCS_SEARCH_ARCHIVE_VERSION", "")

DEEPSET_API_URL = "https://api.cloud.deepset.ai/api/v1"

# The values of the `type` metadata field of the files this script manages. Files of other types are left alone.
DOCS_FILE_TYPES = {"documentation", "api-reference"}

# If there are more files to delete than this limit, it's likely that something went wrong in the upload process.
MAX_DELETIONS_SAFETY_LIMIT = 20

# How many files to delete with one request.
DELETION_BATCH_SIZE = 100

# How long to wait for the indexes to process the uploaded files before skipping the check.
INDEXING_TIMEOUT_SECONDS = 20 * 60

# The stable version is served at the root of the section: docs/agents/index.html.
# The other versions have their own directory: docs/3.5/agents/index.html, docs/3.7-unstable/agents/index.html,
# docs/next/agents/index.html.
OTHER_VERSION_DIR = re.compile(r"\d+\.\d+(-unstable)?|next")
RELEASED_VERSION_DIR = re.compile(r"\d+\.\d+")
# The files of the stable version are named after their page: agents.html. The files of other versions have their
# version in front: 3.5__agents.html.
VERSION_PREFIX = re.compile(r"(\d+\.\d+)__")
# The "Edit this page" link of a page leads to its source file on GitHub.
EDIT_LINK = re.compile(r'<a href="([^"]+)"[^>]*class="theme-edit-this-page"')


def built_past_versions(build_dir: Path) -> list[str]:
    """
    List the released versions that the build contains next to the stable one.
    """
    return sorted(
        f.name for f in (build_dir / "docs").iterdir() if f.is_dir() and RELEASED_VERSION_DIR.fullmatch(f.name)
    )


def read_page(html_file: Path) -> tuple[str, str | None]:
    """
    Read what identifies the content of a page, and the Haystack version the page documents.

    The HTML of a page names script and style files that change with every build, so it can't tell whether the
    page changed. The Markdown copy that the build writes next to each page holds only the content: docs/agents.md
    for docs/agents/index.html. Without a Markdown copy, the HTML is used and the page is uploaded on every run.

    Returns the content and the version, which is None if the page doesn't state one.
    """
    page_dir = html_file.parent
    markdown_file = page_dir.parent / f"{page_dir.name}.md"
    content = markdown_file.read_text() if markdown_file.is_file() else html_file.read_text()
    # The Markdown copy starts with a few header lines, one of them is "Version: 3.6".
    version = re.search(r"^Version: (\S+)$", content[:500], flags=re.MULTILINE)
    return content, version.group(1) if version else None


def collect_docs_files(
    *, build_dir: Path, version: str | None, archived: bool, synced_at: int
) -> list[DeepsetCloudFile]:
    """
    Collect all HTML files of one docs version from the docs and reference directories.

    :param build_dir: The directory with the built docs site.
    :param version: The directory of the version, such as "3.5". None for the stable version.
    :param archived: Whether the docs site no longer shows this version.
    :param synced_at: The time of this run.

    Returns a list of DeepsetCloudFile objects.
    """
    files = []
    for section in ("docs", "reference"):
        section_dir = build_dir / section / version if version else build_dir / section
        if not section_dir.is_dir():
            continue
        for subfolder in section_dir.iterdir():
            if not subfolder.is_dir() or (version is None and OTHER_VERSION_DIR.fullmatch(subfolder.name)):
                continue
            for html_file in subfolder.rglob("*.html"):
                content, haystack_version = read_page(html_file)
                meta: dict[str, Any] = {
                    "type": "api-reference" if section == "reference" else "documentation",
                    # The newest released version. Search uses it when no version is asked for.
                    "latest": version is None,
                    # The search of the docs site only covers the stable version.
                    "site_search": version is None,
                    # The docs site has no pages for an archived version, so results can't link to it.
                    "archived": archived,
                }
                if haystack_version or version:
                    meta["haystack_version"] = haystack_version or version
                html = html_file.read_text()
                if archived and (edit_link := EDIT_LINK.search(html)):
                    # The address of the page on the docs site redirects to the stable version.
                    meta["source_url"] = edit_link.group(1)
                # A page is uploaded again when its content or the metadata above changes.
                digest = hashlib.sha256(f"{json.dumps(meta, sort_keys=True)}\n{content}".encode()).hexdigest()
                files.append(
                    DeepsetCloudFile(
                        # The build produces files like docs/agents/index.html or reference/agents-api/index.html.
                        # For file names, we want to use the parent directory name (agents.html or agents-api.html).
                        # Other versions than the stable one get their version in front: 3.5__agents.html.
                        name=f"{version}__{html_file.parent.name}.html" if version else f"{html_file.parent.name}.html",
                        text=html,
                        meta={**meta, "content_hash": digest, "synced_at": synced_at},
                    )
                )
    return files


def list_synced_files() -> dict[str, dict[str, Any]]:
    """
    List the docs files in the deepset workspace.

    Returns the metadata of each file by file name.
    """
    return {
        f.name: f.meta
        for batch in list_files(workspace_name=DEEPSET_WORKSPACE_DOCS_SEARCH, api_key=DEEPSET_API_KEY_DOCS_SEARCH)
        for f in batch
        if f.meta.get("type") in DOCS_FILE_TYPES
    }


def delete_files(file_names: list[str]) -> None:
    """
    Delete files from the deepset workspace.
    """
    url = f"{DEEPSET_API_URL}/workspaces/{DEEPSET_WORKSPACE_DOCS_SEARCH}/files"
    headers = {"Accept": "application/json", "Authorization": f"Bearer {DEEPSET_API_KEY_DOCS_SEARCH}"}
    for start in range(0, len(file_names), DELETION_BATCH_SIZE):
        payload = {"names": file_names[start : start + DELETION_BATCH_SIZE]}
        response = requests.delete(url, json=payload, headers=headers, timeout=300)
        response.raise_for_status()


def index_problems(index_name: str) -> list[str]:
    """
    Wait until an index has processed the files of the workspace and return what is wrong with it.

    An index is not as expected if files failed, or if it holds more files than the workspace: then it still has
    copies of files that were replaced or deleted, and search returns outdated pages.
    """
    url = f"{DEEPSET_API_URL}/workspaces/{DEEPSET_WORKSPACE_DOCS_SEARCH}/indexes/{index_name}"
    headers = {"Accept": "application/json", "Authorization": f"Bearer {DEEPSET_API_KEY_DOCS_SEARCH}"}
    deadline = time.monotonic() + INDEXING_TIMEOUT_SECONDS
    while True:
        response = requests.get(url, headers=headers, timeout=60)
        response.raise_for_status()
        index = response.json()
        if index.get("desired_status") == "UNDEPLOYED":
            print(f"Index {index_name} is disabled. Skipping its check.")
            return []
        status = index.get("status") or {}
        # The files of an index are counted with its file list, which has one entry per file. The status has an
        # `indexed_file_count` too, but above about 3,000 files that is an estimate, off by some files either way.
        response = requests.get(f"{url}/files_with_status", params={"limit": 1}, headers=headers, timeout=60)
        response.raise_for_status()
        held = response.json().get("total")
        total = status.get("total_file_count")
        if held is None or total is None:
            return [f"Index {index_name} did not report its file counts, so it could not be checked."]
        # The pending files alone don't tell whether an index is done: they are 0 until uploaded files are queued.
        pending = status.get("pending_file_count", 0)
        if not pending and held >= total:
            break
        if time.monotonic() > deadline:
            print(
                f"Index {index_name} is still indexing: it holds {held} of {total} files and {pending} are pending. "
                "Skipping its check."
            )
            return []
        time.sleep(30)

    print(f"Index {index_name}: {status}, files in the index: {held}")
    failed = status.get("failed_file_count", 0)
    problems = []
    if failed > 0:
        problems.append(f"Index {index_name} failed to index {failed} files.")
    if held > total:
        problems.append(f"Index {index_name} holds {held} files, but the workspace has only {total}.")
    return problems


if __name__ == "__main__":
    synced_at = time.time_ns()
    print(f"Sync time: {synced_at}")

    build_dir = Path(__file__).parent.parent.parent / "docs-website" / "build"
    if DOCS_SEARCH_ARCHIVE_VERSION and not RELEASED_VERSION_DIR.fullmatch(DOCS_SEARCH_ARCHIVE_VERSION):
        print(f"'{DOCS_SEARCH_ARCHIVE_VERSION}' is not a version such as 2.31. Exiting.")
        sys.exit(1)
    if DOCS_SEARCH_ARCHIVE_VERSION:
        versions: list[str | None] = [DOCS_SEARCH_ARCHIVE_VERSION]
    elif DOCS_SEARCH_PAST_VERSIONS:
        versions = [None, *built_past_versions(build_dir)]
    else:
        versions = [None]

    print(f"Collecting docs files from build directory for: {[version or 'stable' for version in versions]}")
    dc_files = [
        dc_file
        for version in versions
        for dc_file in collect_docs_files(
            build_dir=build_dir, version=version, archived=bool(DOCS_SEARCH_ARCHIVE_VERSION), synced_at=synced_at
        )
    ]
    print(f"Collected {len(dc_files)} docs files")

    if len(dc_files) == 0:
        print("No docs files found. Something is wrong. Exiting.")
        sys.exit(1)

    file_names = [f.name for f in dc_files]
    duplicate_names = sorted({name for name in file_names if file_names.count(name) > 1})
    if duplicate_names:
        print(f"Several pages would be uploaded under the same file name: {duplicate_names}. Exiting.")
        sys.exit(1)

    print("Listing docs files from deepset")
    synced_files = list_synced_files()
    changed_files = [f for f in dc_files if synced_files.get(f.name, {}).get("content_hash") != f.meta["content_hash"]]

    # A run for an archived version only manages the files of that version. A regular run manages all others.
    if DOCS_SEARCH_ARCHIVE_VERSION:
        managed_files = {
            name: meta
            for name, meta in synced_files.items()
            if meta.get("archived") and meta.get("haystack_version") == DOCS_SEARCH_ARCHIVE_VERSION
        }
    else:
        managed_files = {name: meta for name, meta in synced_files.items() if not meta.get("archived")}
    print(f"Found {len(managed_files)} docs files in deepset, {len(changed_files)} files to upload")

    # A version that is no longer synced is removed as a whole. This happens when a release moves the oldest version
    # out of the docs site. From a version that is still synced, only a few pages disappear at a time.
    old_files_names = sorted(set(managed_files) - set(file_names))
    old_version_files_names = [
        name for name in old_files_names if (prefix := VERSION_PREFIX.match(name)) and prefix.group(1) not in versions
    ]
    old_page_files_names = sorted(set(old_files_names) - set(old_version_files_names))

    if len(changed_files) > 0:
        print("Uploading docs files to deepset")
        summary = upload_texts(
            workspace_name=DEEPSET_WORKSPACE_DOCS_SEARCH,
            files=changed_files,
            api_key=DEEPSET_API_KEY_DOCS_SEARCH,
            blocking=True,  # Very important to ensure that DC is up to date when we delete files and check indexes
            timeout_s=300,
            show_progress=True,
            write_mode=WriteMode.OVERWRITE,
            enable_parallel_processing=True,
        )
        print(f"Uploaded docs files to deepset\n{summary}")
        if summary.failed_upload_count > 0:
            print("Failed to upload some docs files. Stopping to prevent risky deletion of old files.")
            sys.exit(1)

    print(
        f"Found {len(old_page_files_names)} old files to delete, "
        f"and {len(old_version_files_names)} files of versions that are no longer synced"
    )
    if len(old_page_files_names) > MAX_DELETIONS_SAFETY_LIMIT:
        print(
            f"Found >{MAX_DELETIONS_SAFETY_LIMIT} old files to delete. "
            "Stopping because something could have gone wrong in the upload process."
        )
        sys.exit(1)

    if len(old_files_names) > 0:
        print("Deleting old docs files from deepset")
        delete_files(old_files_names)
        print("Deleted old docs files from deepset")

    problems = []
    for index_name in filter(None, (name.strip() for name in DEEPSET_INDEXES_DOCS_SEARCH.split(","))):
        problems.extend(index_problems(index_name))
    if problems:
        print("\n".join(problems))
        sys.exit(1)
