#!/usr/bin/env bash
# Installs qev (OneJev at the commit in ONEJEV_COMMIT, with serve.patch applied) into the current Python
# environment, without its dependencies: the same source Dockerfile.g6e builds its wheel from.
#
#   third_party/qev/install.sh            # pip install --no-deps
#   third_party/qev/install.sh --check    # only fetch and check that the patch applies
#
# The CPU test job uses it: the tests import qev.schema, qev.prompt and qev.media, which need pydantic only.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
commit="$(tr -d '[:space:]' < "${here}/ONEJEV_COMMIT")"
work="$(mktemp -d)"
trap 'rm -rf "${work}"' EXIT

git init -q "${work}/OneJev"
cd "${work}/OneJev"
git remote add origin https://github.com/OmniJev/OneJev.git
git fetch -q --depth 1 origin "${commit}"
git checkout -q FETCH_HEAD
test "$(git rev-parse HEAD)" = "${commit}"
git apply --check "${here}/serve.patch"
git apply "${here}/serve.patch"
test -f qev/readout.py

if [ "${1:-}" = "--check" ]; then
    echo "serve.patch applies to OneJev ${commit}"
    exit 0
fi
python -m pip install --quiet --no-deps .
python -c "import qev.schema, qev.prompt, qev.media; print('qev installed from OneJev ${commit}')"
