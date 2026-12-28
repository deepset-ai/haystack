"""
This script creates an unstable documentation version at the time of branch-off for a new Haystack release.

Between branch-off and the actual release, two unstable doc versions coexist.
If we branch off for 2.20, we have:
1. the target unstable version, 2.20-unstable (lives in docs-website/versioned_docs/version-2.20-unstable)
2. the next unstable version, 2.21-unstable (lives in docs-website/docs)

This script takes care of all the necessary updates to the documentation website.
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

VERSION_VALIDATOR = re.compile(r"^[0-9]+\.[0-9]+$")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-v", "--new-version", help="The new unstable version that is being created (e.g. 2.20).", required=True
    )
    args = parser.parse_args()

    if VERSION_VALIDATOR.match(args.new_version) is None:
        sys.exit("Version must be formatted like so <major>.<minor>")

    target_version = f"{args.new_version}"  # e.g., "2.20" - the target release version
    major, minor = args.new_version.split(".")

    target_unstable = f"{target_version}-unstable"  # e.g., "2.20-unstable"
    next_unstable = f"{major}.{int(minor) + 1}-unstable"  # e.g., "2.21-unstable" - next cycle

    versions = [
        folder.replace("version-", "")
        for folder in os.listdir("docs-website/versioned_docs")
        if os.path.isdir(os.path.join("docs-website/versioned_docs", folder))
    ]

    # Check if the versions we're about to create already exist in versioned_docs
    if target_version in versions:
        sys.exit(f"{target_version} already exists (already released). Aborting.")
    if target_unstable in versions:
        print(f"{target_unstable} already exists. Nothing to do.")
        sys.exit(0)

    # Create new unstable from the currently existing one.
    # The new unstable will be made stable at a later time by another workflow
    print(f"Creating new unstable version {target_unstable} from main")

    ### Docusaurus updates

    # copy docs to versioned_docs/version-target_unstable
    shutil.copytree(
        src="docs-website/docs",
        dst=f"docs-website/versioned_docs/version-{target_unstable}",
        ignore=shutil.ignore_patterns("AGENTS.md"),
    )

    # copy reference to reference_versioned_docs/version-target_unstable
    shutil.copytree("docs-website/reference", f"docs-website/reference_versioned_docs/version-{target_unstable}")

    # generate versioned_sidebars/version-target_unstable-sidebars.json from the current sidebars.js
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tmp:
        tmp_path = tmp.name
    subprocess.run(
        ["node", "docs-website/scripts/extract_sidebar.mjs", "docs-website/sidebars.js", tmp_path], check=True
    )
    docs_sidebar_dest = f"docs-website/versioned_sidebars/version-{target_unstable}-sidebars.json"
    shutil.move(tmp_path, docs_sidebar_dest)

    # generate reference_versioned_sidebars/version-target_unstable-sidebars.json from the current reference-sidebars.js
    ref_sidebar_dest = f"docs-website/reference_versioned_sidebars/version-{target_unstable}-sidebars.json"
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tmp:
        tmp_path = tmp.name
    subprocess.run(
        ["node", "docs-website/scripts/extract_sidebar.mjs", "docs-website/reference-sidebars.js", tmp_path], check=True
    )
    shutil.move(tmp_path, ref_sidebar_dest)

    # add unstable version to versions.json
    with open("docs-website/versions.json") as f:
        versions_list = json.load(f)
    versions_list.insert(0, target_unstable)
    with open("docs-website/versions.json", "w") as f:
        json.dump(versions_list, f)

    # add unstable version to reference_versions.json
    with open("docs-website/reference_versions.json") as f:
        reference_versions_list = json.load(f)
    reference_versions_list.insert(0, target_unstable)
    with open("docs-website/reference_versions.json", "w") as f:
        json.dump(reference_versions_list, f)

    # in docusaurus.config.js, replace the target unstable version with the next unstable version
    with open("docs-website/docusaurus.config.js") as f:
        config = f.read()
    config = config.replace(f"label: '{target_unstable}'", f"label: '{next_unstable}'")
    with open("docs-website/docusaurus.config.js", "w") as f:
        f.write(config)

    # Stable versions outside the build budget are not reachable on the website: redirect them to the current version
    max_versions_match = re.search(r"const MAX_TOTAL_VERSIONS = (\d+);", config)
    if max_versions_match is None:
        sys.exit("Can't find MAX_TOTAL_VERSIONS in docs-website/docusaurus.config.js")

    unstable_versions = [v for v in versions_list if v.endswith("-unstable")]
    stable_versions = [v for v in versions_list if not v.endswith("-unstable")]
    # the current version (docs/) always takes one slot, each unstable version takes one more
    active_stable_count = max(0, int(max_versions_match.group(1)) - 1 - len(unstable_versions))
    inactive_versions = stable_versions[active_stable_count:]

    with open("docs-website/vercel.json") as f:
        vercel_config = json.load(f)
    existing_redirects = vercel_config.get("redirects", [])
    existing_sources = {r.get("source") for r in existing_redirects}

    new_redirects = []
    for v in inactive_versions:
        for base in ("docs", "reference"):
            source = f"/{base}/{v}/:slug*"
            if source not in existing_sources:
                new_redirects.append({"source": source, "destination": f"/{base}/:slug*", "permanent": True})

    # Redirect retired versions to stable first so page renames still apply
    # Example: /docs/3.3/openaigenerator -> /docs/openaigenerator -> /docs/openaichatgenerator
    vercel_config["redirects"] = new_redirects + existing_redirects
    with open("docs-website/vercel.json", "w") as f:
        json.dump(vercel_config, f, indent=2)
        f.write("\n")
    print(f"Updated vercel.json with {len(new_redirects)} redirect(s) for inactive versions: {inactive_versions}")
