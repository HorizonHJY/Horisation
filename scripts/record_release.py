#!/usr/bin/env python3
"""Write today's release row from release.json into app_releases.

Called by scripts/deploy.sh after the service restart succeeds. Failed
deploys never reach here, so a row in the table always means the service
answered at that version. Idempotent on `version`: re-running the script
for the same deploy does not duplicate rows and only corrects stale fields.
"""
import argparse
import json
import os
import sys


def main() -> int:
    parser = argparse.ArgumentParser(description='Record a production release.')
    parser.add_argument('--file', default=None,
                        help='Path to release.json (default: repo root).')
    parser.add_argument('--deploy-run-id', default=os.environ.get('DEPLOY_RUN_ID'),
                        help='CI / deploy workflow run id, for traceability.')
    parser.add_argument('--created-by', default=os.environ.get('DEPLOY_ACTOR') or 'deploy',
                        help='Who/what triggered this deploy (defaults to "deploy").')
    args = parser.parse_args()

    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, repo_root)

    path = args.file or os.path.join(repo_root, 'release.json')
    try:
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except FileNotFoundError:
        print(f'[record_release] release.json not found at {path}; skipping.', file=sys.stderr)
        return 0
    except json.JSONDecodeError as e:
        print(f'[record_release] release.json is not valid JSON: {e}', file=sys.stderr)
        return 2

    version = (data.get('version') or '').strip()
    if not version:
        print('[record_release] release.json has no version; skipping.', file=sys.stderr)
        return 2

    from Backend.Controller.release_db import init_release_db, record_release, _parse_iso

    init_release_db()
    released_at = None
    if data.get('released_at'):
        try:
            released_at = _parse_iso(data['released_at'])
        except Exception:
            released_at = None

    result = record_release(
        version=version,
        git_sha=data.get('git_sha'),
        summary_zh=data.get('summary_zh') or '',
        summary_en=data.get('summary_en') or '',
        released_at=released_at,
        deploy_run_id=args.deploy_run_id,
        created_by=args.created_by,
    )
    print(f"[record_release] {result.get('action')}: {version} ({(data.get('git_sha') or '')[:12]})")
    return 0


if __name__ == '__main__':
    sys.exit(main())
