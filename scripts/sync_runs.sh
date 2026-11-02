#!/usr/bin/env bash
# Mirror the corrector's runs between this clone and a private S3 bucket. The only place S3 appears in the project.
#
#     scripts/sync_runs.sh up   [bucket]    # on the training machine, after each run: checkpoints, records, outputs, results
#     scripts/sync_runs.sh down [bucket]    # on a laptop with the same clone layout: bring everything back
#
# The bucket is the argument or $CAPSTONE_BUCKET (the name only, no s3:// prefix). Credentials come from the
# machine's IAM role or the usual aws configuration; nothing is read from the repository. Two prefixes are kept:
#     s3://<bucket>/corrector/          <-> data/corrector/      (git-ignored: checkpoints, run.json, selection.json, outputs/)
#     s3://<bucket>/results/corrector/  <-> results/corrector/   (committed aggregates and records)
# Nothing is ever deleted on either side; a run folder removed locally stays in the bucket until removed by hand.
set -euo pipefail
cd "$(dirname "$0")/.."

direction="${1:-}"
bucket="${2:-${CAPSTONE_BUCKET:-}}"
if [[ "$direction" != "up" && "$direction" != "down" ]]; then
    echo "usage: scripts/sync_runs.sh up|down [bucket]   (bucket defaults to \$CAPSTONE_BUCKET)" >&2
    exit 2
fi
if [[ -z "$bucket" ]]; then
    echo "error: no bucket given and CAPSTONE_BUCKET is not set" >&2
    exit 2
fi
command -v aws >/dev/null 2>&1 || { echo "error: the aws command line tool is not installed" >&2; exit 1; }

sync() {  # sync <local dir> <s3 prefix>
    if [[ "$direction" == "up" ]]; then
        [[ -d "$1" ]] || { echo "skip: $1 does not exist here"; return; }
        aws s3 sync "$1" "s3://$bucket/$2"
    else
        mkdir -p "$1"
        aws s3 sync "s3://$bucket/$2" "$1"
    fi
}

echo "bucket s3://$bucket, direction $direction"
sync data/corrector corrector
sync results/corrector results/corrector
echo "done"
