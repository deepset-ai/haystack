"""
This script syncs the Haystack docs HTML files to the deepset workspace for search indexing.

It is used in the docs_search_sync.yml workflow.

1. Collects all HTML files from the docs and reference directories for the stable Haystack version.
2. Uploads the HTML files that are new or whose content changed to the deepset workspace.
    - A hash of the page content is stored as file metadata and compared with the build on the next run.
3. Deletes the HTML files that are no longer part of the build from the deepset workspace.
    - Only a small number of deletions is expected.
    - In case MAX_DELETIONS_SAFETY_LIMIT is exceeded, we block the deletion.
4. Checks that the indexes listed in DEEPSET_INDEXES_DOCS_SEARCH processed the files.
"""

import hashlib
import os
import re
import sys
import time
from pathlib import Path

import requests
from deepset_cloud_sdk.workflows.sync_client.files import DeepsetCloudFile, WriteMode, list_files, upload_texts

DEEPSET_WORKSPACE_DOCS_SEARCH = os.environ["DEEPSET_WORKSPACE_DOCS_SEARCH"]
DEEPSET_API_KEY_DOCS_SEARCH = os.environ["DEEPSET_API_KEY_DOCS_SEARCH"]
# Comma-separated names of the indexes to check after the sync. No check if empty.
DEEPSET_INDEXES_DOCS_SEARCH = os.environ.get("DEEPSET_INDEXES_DOCS_SEARCH", "")

DEEPSET_API_URL = "https://api.cloud.deepset.ai/api/v1"

# The values of the `type` metadata field of the files this script manages. Files of other types are left alone.
DOCS_FILE_TYPES = {"documentation", "api-reference"}

# If there are more files to delete than this limit, it's likely that something went wrong in the upload process.
MAX_DELETIONS_SAFETY_LIMIT = 20

# How long to wait for the indexes to process the uploaded files before skipping the check.
INDEXING_TIMEOUT_SECONDS = 20 * 60


def content_hash(html_file: Path, file_type: str) -> tuple[str, str | None]:
    """
    Hash the content of a page and read the Haystack version it documents.

    The HTML of a page names script and style files that change with every build, so it can't tell whether the
    page changed. The Markdown copy that the build writes next to each page holds only the content: docs/agents.md
    for docs/agents/index.html. Without a Markdown copy, the HTML is hashed and the page is uploaded on every run.

    Returns the hash and the version, which is None if the page doesn't state one.
    """
    page_dir = html_file.parent
    markdown_file = page_dir.parent / f"{page_dir.name}.md"
    content = markdown_file.read_text() if markdown_file.is_file() else html_file.read_text()
    # The Markdown copy starts with a few header lines, one of them is "Version: 3.6".
    version = re.search(r"^Version: (\S+)$", content[:500], flags=re.MULTILINE)
    digest = hashlib.sha256(f"{file_type}\n{content}".encode()).hexdigest()
    return digest, version.group(1) if version else None


def collect_docs_files(synced_at: int) -> list[DeepsetCloudFile]:
    """
    Collect all HTML files from the docs and reference directories.

    Returns a list of DeepsetCloudFile objects.
    """
    repo_root = Path(__file__).parent.parent.parent
    build_dir = repo_root / "docs-website" / "build"
    # The stable version is served at the root of the section: docs/agents/index.html.
    # The other versions have their own directory: docs/2.31/agents/index.html, docs/3.1-unstable/agents/index.html,
    # docs/next/agents/index.html. We want to exclude those directories.
    exclude_dir = re.compile(r"\d+\.\d+(-unstable)?|next")

    files = []
    for section in ("docs", "reference"):
        file_type = "api-reference" if section == "reference" else "documentation"
        for subfolder in (build_dir / section).iterdir():
            if subfolder.is_dir() and not exclude_dir.fullmatch(subfolder.name):
                for html_file in subfolder.rglob("*.html"):
                    digest, haystack_version = content_hash(html_file, file_type)
                    meta = {"type": file_type, "content_hash": digest, "synced_at": synced_at}
                    if haystack_version:
                        meta["haystack_version"] = haystack_version
                    files.append(
                        DeepsetCloudFile(
                            # The build produces files like docs/agents/index.html or reference/agents-api/index.html.
                            # For file names, we want to use the parent directory name (agents.html or agents-api.html)
                            name=f"{html_file.parent.name}.html",
                            text=html_file.read_text(),
                            meta=meta,
                        )
                    )
    return files


def list_synced_files() -> dict[str, str | None]:
    """
    List the docs files in the deepset workspace.

    Returns the content hash of each file by file name. The hash is None for files uploaded without one.
    """
    return {
        f.name: f.meta.get("content_hash")
        for batch in list_files(workspace_name=DEEPSET_WORKSPACE_DOCS_SEARCH, api_key=DEEPSET_API_KEY_DOCS_SEARCH)
        for f in batch
        if f.meta.get("type") in DOCS_FILE_TYPES
    }


def delete_files(file_names: list[str]) -> None:
    """
    Delete files from the deepset workspace.
    """
    url = f"{DEEPSET_API_URL}/workspaces/{DEEPSET_WORKSPACE_DOCS_SEARCH}/files"
    payload = {"names": file_names}
    headers = {"Accept": "application/json", "Authorization": f"Bearer {DEEPSET_API_KEY_DOCS_SEARCH}"}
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
        status = response.json().get("status") or {}
        if "total_file_count" not in status:
            return [f"Index {index_name} did not report its file counts, so it could not be checked."]
        if not status.get("pending_file_count"):
            break
        if time.monotonic() > deadline:
            print(f"Index {index_name} is still indexing {status['pending_file_count']} files. Skipping its check.")
            return []
        time.sleep(30)

    print(f"Index {index_name}: {status}")
    failed = status.get("failed_file_count", 0)
    processed = status.get("indexed_file_count", 0) + status.get("indexed_no_documents_file_count", 0) + failed
    total = status.get("total_file_count", 0)
    problems = []
    if failed > 0:
        problems.append(f"Index {index_name} failed to index {failed} files.")
    if processed > total:
        problems.append(f"Index {index_name} holds {processed} files, but the workspace has only {total}.")
    return problems


if __name__ == "__main__":
    synced_at = time.time_ns()
    print(f"Sync time: {synced_at}")

    print("Collecting docs files from build directory")
    dc_files = collect_docs_files(synced_at)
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
    changed_files = [f for f in dc_files if synced_files.get(f.name) != f.meta["content_hash"]]
    old_files_names = sorted(set(synced_files) - set(file_names))
    print(f"Found {len(synced_files)} docs files in deepset, {len(changed_files)} files to upload")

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

    print(f"Found {len(old_files_names)} old files to delete")
    if len(old_files_names) > MAX_DELETIONS_SAFETY_LIMIT:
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
