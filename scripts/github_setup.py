#!/usr/bin/env python3
"""GitHub repository setup script for hermes-org.

Usage:
    set GITHUB_TOKEN=ghp_xxxxxxxxxxxx
    python scripts/github_setup.py

This script:
1. Creates the hermes-org repository on GitHub (or uses existing)
2. Sets repository topics
3. Sets repository description
4. Sets repository about/website URL pointing to hermes
"""

import json
import os
import sys
import urllib.request
import urllib.error

GITHUB_TOKEN = os.getenv("GITHUB_TOKEN", "")
if not GITHUB_TOKEN:
    print("ERROR: GITHUB_TOKEN environment variable not set.")
    print("Run: set GITHUB_TOKEN=ghp_xxxxxxxxxxxx")
    sys.exit(1)

REPO_NAME = "hermes-org"
REPO_DESCRIPTION = (
    "Team AI agent built on Hermes Agent — "
    "Feishu-native, per-user memory isolation, "
    "layered skills, embedded RAG knowledge retrieval"
)
REPO_TOPICS = [
    "hermes", "hermes-agent", "team-agent", "feishu", "lark",
    "rag", "ai-agent", "llm", "knowledge-base", "team-collaboration",
    "sqlite", "agent-framework",
]
HERMES_URL = "https://github.com/NousResearch/hermes-agent"
RAGFLOW_URL = "https://github.com/infiniflow/ragflow"


def api_request(method, path, data=None):
    """Make a GitHub REST API request."""
    url = f"https://api.github.com{path}"
    headers = {
        "Authorization": f"Bearer {GITHUB_TOKEN}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    body = json.dumps(data).encode() if data else None
    req = urllib.request.Request(url, data=body, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req) as resp:
            content = resp.read().decode()
            return json.loads(content) if content else {}
    except urllib.error.HTTPError as e:
        error_body = e.read().decode() if e.fp else "{}"
        try:
            error_data = json.loads(error_body)
        except json.JSONDecodeError:
            error_data = {"message": error_body}
        return {"error": True, "status": e.code, "message": error_data.get("message", str(e))}


def get_username():
    """Get the authenticated user's login name."""
    data = api_request("GET", "/user")
    if data.get("error"):
        print(f"  Failed to get user info: {data.get('message')}")
        return None
    return data.get("login")


def create_repo(username):
    """Create the repository (or use existing)."""
    print(f"\n1. Creating repository {username}/{REPO_NAME}...")

    # Check if repo already exists
    existing = api_request("GET", f"/repos/{username}/{REPO_NAME}")
    if not existing.get("error"):
        print(f"  Repository already exists: {existing.get('html_url')}")
        return existing

    # Create new repo
    data = {
        "name": REPO_NAME,
        "description": REPO_DESCRIPTION,
        "private": False,
        "has_issues": True,
        "has_projects": False,
        "has_wiki": False,
    }
    result = api_request("POST", "/user/repos", data=data)
    if result.get("error"):
        print(f"  Failed to create repo: {result.get('message')}")
        return None

    print(f"  Created: {result.get('html_url')}")
    return result


def set_topics(username):
    """Set repository topics."""
    print(f"\n2. Setting topics: {', '.join(REPO_TOPICS)}...")

    # GitHub API for topics uses a special Accept header
    url = f"https://api.github.com/repos/{username}/{REPO_NAME}/topics"
    headers = {
        "Authorization": f"Bearer {GITHUB_TOKEN}",
        "Accept": "application/vnd.github.mercy-preview+json",
    }
    data = {"names": REPO_TOPICS}
    body = json.dumps(data).encode()
    req = urllib.request.Request(url, data=body, headers=headers, method="PUT")
    try:
        with urllib.request.urlopen(req) as resp:
            result = json.loads(resp.read().decode())
            print(f"  Topics set: {result.get('names')}")
            return result
    except urllib.error.HTTPError as e:
        error_body = e.read().decode() if e.fp else "{}"
        print(f"  Failed: {e.code} {error_body}")
        return None


def set_description(username):
    """Set repository description."""
    print(f"\n3. Setting description...")

    data = {
        "description": REPO_DESCRIPTION,
        "homepage": HERMES_URL,
    }
    result = api_request(
        "PATCH", f"/repos/{username}/{REPO_NAME}", data=data,
    )
    if result.get("error"):
        print(f"  Failed: {result.get('message')}")
    else:
        print(f"  Description: {result.get('description')}")
        print(f"  Homepage/About: {result.get('homepage')}")


def print_remotes(username):
    """Print git remote commands."""
    print(f"\n4. Git remotes to add:")
    print(f"   git remote add origin https://github.com/{username}/{REPO_NAME}.git")
    print(f"   git push -u origin master")
    print(f"\n   Or if you prefer SSH:")
    print(f"   git remote add origin git@github.com:{username}/{REPO_NAME}.git")


def main():
    print("=" * 60)
    print("  Hermes-Org GitHub Setup")
    print("=" * 60)

    username = get_username()
    if not username:
        print("Failed to authenticate. Check your GITHUB_TOKEN.")
        sys.exit(1)
    print(f"Authenticated as: {username}")

    repo = create_repo(username)
    if not repo:
        print("Failed to create repository.")
        sys.exit(1)

    set_topics(username)
    set_description(username)
    print_remotes(username)

    print(f"\n{'=' * 60}")
    print("Done! Repository is ready at:")
    print(f"  https://github.com/{username}/{REPO_NAME}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
