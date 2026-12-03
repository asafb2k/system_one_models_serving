#!/usr/bin/env bash
# Smoke test of a deployed bison-1: /healthz, /readyz, /metrics, the serving profile (precision, layers in VRAM,
# fast attention), /v1/models, that a wrong key is refused, and two live /v1/systemone requests (sentiment with
# a known answer, and a Tic-Tac-Toe position with three questions in one pass). The checks themselves are in
# k8s/components/smoke-hook/smoke.py, the script ArgoCD also runs after every sync.
#
#   bash deploy/smoke-test.sh                 through kubectl port-forward to the pod (needs kubectl access)
#   BISON_URL=https://bison.example.com BISON_API_KEY=... bash deploy/smoke-test.sh
#                                             against a URL; the management port is then not checked
#
# Environment:
#   BISON_URL            API base URL. Unset: port-forward to deployment/bison-1 in the cluster.
#   BISON_MGMT_URL       management base URL (port 9010). Set by the port-forward; otherwise optional.
#   BISON_PUBLIC_URL     public entry (Ingress) to verify: the API answers there, /healthz and /metrics do not.
#   BISON_API_KEY        default: read from the Secret bison-1-secrets
#   BISON_NAMESPACE      default bison-1
#   KUBECTL              default: kubectl, or "k3s kubectl" on a K3s node
#   BISON_SMOKE_INSECURE=1   accept a self-signed certificate
#   BISON_SMOKE_STRICT=1     also fail when the model misses the winning Tic-Tac-Toe move
#   BISON_REQUIRE_RESIDENT, BISON_REQUIRE_FAST_ATTN
#                        fail unless every layer is in VRAM / the Triton attention kernels are in use.
#                        Default: read from the cluster's ConfigMap (the server's own settings), else off.
# Further arguments are passed to smoke.py (see its --help).
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SMOKE_PY="$HERE/k8s/components/smoke-hook/smoke.py"
NAMESPACE="${BISON_NAMESPACE:-bison-1}"
LOCAL_API_PORT="${BISON_SMOKE_API_PORT:-18010}"
LOCAL_MGMT_PORT="${BISON_SMOKE_MGMT_PORT:-19010}"
FORWARD_PID=""

die() { echo "smoke-test: $*" >&2; exit 2; }

[ -f "$SMOKE_PY" ] || die "cannot find $SMOKE_PY"
PYTHON="$(command -v python3 || command -v python || true)"
[ -n "$PYTHON" ] || die "python3 is needed"

if [ -z "${KUBECTL:-}" ]; then
  if command -v kubectl >/dev/null; then KUBECTL="kubectl"
  elif command -v k3s >/dev/null; then KUBECTL="k3s kubectl"
  else KUBECTL=""
  fi
fi
kube() {
  [ -n "$KUBECTL" ] || die "kubectl is needed for this (or set BISON_URL and BISON_API_KEY)"
  # KUBECTL may be two words ("k3s kubectl").
  # shellcheck disable=SC2086
  $KUBECTL "$@"
}

cleanup() {
  if [ -n "$FORWARD_PID" ]; then kill "$FORWARD_PID" 2>/dev/null || true; fi
}
trap cleanup EXIT

port_open() {  # port_open <port>: something listens on 127.0.0.1:<port>
  (exec 3<>"/dev/tcp/127.0.0.1/$1") 2>/dev/null
}

if [ -z "${BISON_API_KEY:-}" ] && [ -n "$KUBECTL" ]; then
  BISON_API_KEY="$(kube -n "$NAMESPACE" get secret bison-1-secrets -o 'jsonpath={.data.BISON_API_KEY}' 2>/dev/null \
    | base64 -d 2>/dev/null || true)"
fi
export BISON_API_KEY="${BISON_API_KEY:-}"

# The profile the server was told to hold. The ConfigMap's name carries a content hash, so it is read from the
# Deployment's own environment references.
profile_setting() {  # profile_setting <NAME>: the value in the ConfigMap the Deployment uses, or nothing
  local name="$1" map
  [ -n "$KUBECTL" ] || return 0
  map="$(kube -n "$NAMESPACE" get deployment bison-1 \
    -o 'jsonpath={.spec.template.spec.containers[0].envFrom[0].configMapRef.name}' 2>/dev/null || true)"
  [ -n "$map" ] || return 0
  kube -n "$NAMESPACE" get configmap "$map" -o "jsonpath={.data.$name}" 2>/dev/null || true
}
if [ -z "${BISON_REQUIRE_RESIDENT:-}" ]; then BISON_REQUIRE_RESIDENT="$(profile_setting BISON_REQUIRE_RESIDENT)"; fi
if [ -z "${BISON_REQUIRE_FAST_ATTN:-}" ]; then BISON_REQUIRE_FAST_ATTN="$(profile_setting BISON_REQUIRE_FAST_ATTN)"; fi
export BISON_REQUIRE_RESIDENT="${BISON_REQUIRE_RESIDENT:-}" BISON_REQUIRE_FAST_ATTN="${BISON_REQUIRE_FAST_ATTN:-}"

if [ -z "${BISON_URL:-}" ]; then
  # Port-forward goes straight to the pod, so the management port is reachable without any Service or Ingress.
  kube -n "$NAMESPACE" port-forward deployment/bison-1 "$LOCAL_API_PORT:8010" "$LOCAL_MGMT_PORT:9010" >/dev/null 2>&1 &
  FORWARD_PID=$!
  for _ in $(seq 1 30); do
    if port_open "$LOCAL_API_PORT" && port_open "$LOCAL_MGMT_PORT"; then break; fi
    kill -0 "$FORWARD_PID" 2>/dev/null || die "kubectl port-forward to deployment/bison-1 in namespace $NAMESPACE failed"
    sleep 1
  done
  port_open "$LOCAL_API_PORT" || die "the port-forward did not open local port $LOCAL_API_PORT"
  export BISON_URL="http://127.0.0.1:$LOCAL_API_PORT"
  export BISON_MGMT_URL="http://127.0.0.1:$LOCAL_MGMT_PORT"
fi
export BISON_URL
export BISON_MGMT_URL="${BISON_MGMT_URL:-}"
export BISON_PUBLIC_URL="${BISON_PUBLIC_URL:-}"

"$PYTHON" "$SMOKE_PY" "$@"
