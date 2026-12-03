#!/usr/bin/env bash
# One command from a fresh AWS g6e instance (NVIDIA L40S) to a live bison-1 API and dashboard:
#
#     git clone https://github.com/asafb2k/system_one_models_serving.git && cd system_one_models_serving
#     sudo GITHUB_TOKEN=<token> bash deploy/bootstrap-g6e.sh
#
# Meant for the AWS Deep Learning Base GPU AMI (Ubuntu), which has the NVIDIA driver and container toolkit.
# deploy/g6e-userdata.sh runs it unattended at first boot, and deploy/cloudformation/bison-g6e.yaml wraps both.
#
# What it does, each step safe to repeat:
#   1. preflight     an L40S is visible, the NVIDIA container runtime is installed
#   2. NVMe          a systemd unit mounts the instance-store NVMe at /mnt/nvme before K3s on every boot and
#                    hands /mnt/nvme/bison/models to uid 10001, the user the pod runs as
#   3. K3s           pinned version, binary and installer verified against pinned SHA-256 values, bundled
#                    Traefik, node label bison-1/accelerator=l40s, RuntimeClass nvidia
#   4. image         starts pulling the server image in the background; with BISON_ARTIFACT_S3_URI, pulls the
#                    weight artifact on the host (the pod has no access to the instance role)
#   5. ArgoCD        pinned version, manifest verified against a pinned SHA-256, UI on NodePort 30443
#   6. secrets       generates bison-1-secrets once and never rotates it; registry and repository credentials
#   7. GitOps        applies argocd/k3s-root-app.yaml; from here ArgoCD installs everything from Git
#   8. TLS           with BISON_DOMAIN and ACME_EMAIL, a Let's Encrypt certificate as Traefik's default
#   9. wait          follows the weights init container until the model is warm, then runs deploy/smoke-test.sh
#  10. summary       prints dashboard URL, API URL, API key, ArgoCD URL and writes them to a root-only file
#
# Settings, all optional environment variables:
#   GITHUB_TOKEN            read access to the repository and its GHCR image, while they are private
#   GITHUB_USER             the account the token belongs to (default: the owner in BISON_REPO_URL)
#   BISON_API_KEY, BISON_UI_PASSWORD, HF_TOKEN
#                           used for a new bison-1-secrets; generated when absent. An existing Secret is kept.
#   BISON_ARTIFACT_S3_URI, BISON_ARTIFACT_HF_REPO
#                           a pre-built weight artifact to pull instead of building on the node. The S3 one is
#                           pulled here, on the host, with the instance role; the Hugging Face one by the pod
#   BISON_DOMAIN, ACME_EMAIL  DNS name that points at this instance, and the Let's Encrypt account e-mail
#   BISON_PUBLIC_IP         default: the instance's public IPv4 from the metadata service
#   BISON_REPO_URL, BISON_REVISION   only for the root Application; the child Applications are read from Git
#   K3S_VERSION, ARGOCD_VERSION, BISON_WAIT_SECONDS (3600), BISON_SKIP_GPU_CHECK (0), BISON_SKIP_SMOKE (0)
#   K3S_BINARY_SHA256, K3S_INSTALLER_SHA256, ARGOCD_MANIFEST_SHA256
#                           required with a K3S_VERSION / ARGOCD_VERSION other than the pinned one: nothing is
#                           downloaded and run as root without a checksum to hold it to
set -Eeuo pipefail

DEFAULT_REPO_URL="https://github.com/asafb2k/system_one_models_serving.git"
BISON_REPO_URL="${BISON_REPO_URL:-$DEFAULT_REPO_URL}"
BISON_REVISION="${BISON_REVISION:-main}"
GITHUB_TOKEN="${GITHUB_TOKEN:-}"
GITHUB_USER="${GITHUB_USER:-}"
# Pinned releases and the SHA-256 of exactly what is downloaded from them:
#   K3s      the amd64 `k3s` binary (the value in the release's sha256sum-amd64.txt) and install.sh at the tag
#   ArgoCD   manifests/install.yaml at the tag
# To move to another release, change the version and its checksums together, in Git.
K3S_PINNED_VERSION="v1.37.2+k3s1"
K3S_PINNED_BINARY_SHA256="265b3ee6a3198ef14033c63ef46cbb32370d83795199fb6d1b01f21575eddbda"
K3S_PINNED_INSTALLER_SHA256="ed01f89fd977bf20ac1516bbebf8370bf3ddbaa55dac8aba610956a4c78cc00b"
ARGOCD_PINNED_VERSION="v3.6.4"
ARGOCD_PINNED_MANIFEST_SHA256="e26d1a14dac27b38af2929a6936954da00f00d4b9721acae37d2fd1c59b2f88d"
K3S_VERSION="${K3S_VERSION:-$K3S_PINNED_VERSION}"
K3S_BINARY_SHA256="${K3S_BINARY_SHA256:-}"
K3S_INSTALLER_SHA256="${K3S_INSTALLER_SHA256:-}"
ARGOCD_VERSION="${ARGOCD_VERSION:-$ARGOCD_PINNED_VERSION}"
ARGOCD_MANIFEST_SHA256="${ARGOCD_MANIFEST_SHA256:-}"
ARGOCD_NODEPORT="${ARGOCD_NODEPORT:-30443}"
BISON_DOMAIN="${BISON_DOMAIN:-}"
ACME_EMAIL="${ACME_EMAIL:-}"
BISON_PUBLIC_IP="${BISON_PUBLIC_IP:-}"
BISON_ARTIFACT_S3_URI="${BISON_ARTIFACT_S3_URI:-}"
BISON_ARTIFACT_HF_REPO="${BISON_ARTIFACT_HF_REPO:-}"
BISON_WAIT_SECONDS="${BISON_WAIT_SECONDS:-3600}"
BISON_SKIP_GPU_CHECK="${BISON_SKIP_GPU_CHECK:-0}"
BISON_SKIP_SMOKE="${BISON_SKIP_SMOKE:-0}"

NS=bison-1
NVME_MOUNT=/mnt/nvme
# The user of the server image (Dockerfile.g6e). Both containers of the pod run as it, never as root.
BISON_UID=10001
NODE_LABEL="bison-1/accelerator=l40s"
OVERLAY=deploy/k8s/overlays/g6e-l40s-k3s
CREDENTIALS_FILE=/root/bison-1-credentials.txt
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export KUBECONFIG=/etc/rancher/k3s/k3s.yaml
STEP="start"
LOG_FOLLOWER_PID=""

log()  { printf '\n\033[1m[bison %s] %s\033[0m\n' "$(date +%H:%M:%S)" "$*"; }
note() { printf '  %s\n' "$*"; }
warn() { printf '  WARNING: %s\n' "$*" >&2; }
die()  { printf '\nERROR in step "%s": %s\n' "$STEP" "$*" >&2; exit 1; }
k()    { k3s kubectl "$@"; }

stop_log_follower() {  # the follower is a subshell with a `kubectl logs -f | sed` pipeline below it
  if [ -n "$LOG_FOLLOWER_PID" ]; then
    pkill -P "$LOG_FOLLOWER_PID" 2>/dev/null || true
    kill "$LOG_FOLLOWER_PID" 2>/dev/null || true
    LOG_FOLLOWER_PID=""
  fi
}
trap stop_log_follower EXIT
trap 'printf "\nERROR in step \"%s\" (line %s). Fix the cause and run the script again: finished steps are skipped.\n" "$STEP" "$LINENO" >&2' ERR

retry() {  # retry <attempts> <seconds between> <command...>
  local attempts="$1" pause="$2" i
  shift 2
  for ((i = 1; i <= attempts; i++)); do
    if "$@"; then return 0; fi
    [ "$i" -lt "$attempts" ] && sleep "$pause"
  done
  return 1
}

fetch_verified() {  # fetch_verified <https url> <sha256> <destination> <mode>
  # Downloads to a temporary file, compares its SHA-256 with the expected one and only then moves it into place.
  # A file that does not match is deleted and never executed or applied.
  local url="$1" want="$2" dest="$3" mode="$4" tmp got
  tmp="$(mktemp)"
  if ! retry 5 5 curl -fsSL --proto '=https' --tlsv1.2 -o "$tmp" "$url"; then
    rm -f "$tmp"
    warn "could not download $url"
    return 1
  fi
  got="$(sha256sum "$tmp" | cut -d' ' -f1)"
  if [ "$got" != "$want" ]; then
    rm -f "$tmp"
    warn "checksum mismatch for $url"
    warn "  expected $want"
    warn "  got      $got"
    return 1
  fi
  install -m "$mode" "$tmp" "$dest"
  rm -f "$tmp"
}

imds() {  # EC2 instance metadata (IMDSv2); prints nothing off EC2
  local token
  token="$(curl -fsS -m 2 -X PUT -H 'X-aws-ec2-metadata-token-ttl-seconds: 300' \
    http://169.254.169.254/latest/api/token 2>/dev/null)" || return 0
  curl -fsS -m 2 -H "X-aws-ec2-metadata-token: $token" "http://169.254.169.254/latest/meta-data/$1" 2>/dev/null || true
}

# ------------------------------------------------------------------------------------------------- 1. preflight
preflight() {
  STEP="preflight"
  log "1/10 Preflight"
  [ "$(id -u)" -eq 0 ] || die "run as root: sudo bash deploy/bootstrap-g6e.sh"
  [ -f "$REPO_DIR/argocd/k3s-root-app.yaml" ] || die "run this script from a checkout of the repository"
  local tool
  for tool in curl openssl base64 awk sed systemctl sha256sum install; do
    command -v "$tool" >/dev/null || die "'$tool' is missing"
  done
  [ "$(uname -m)" = "x86_64" ] || die "this script installs the amd64 build of K3s; found $(uname -m)"

  # Checksums: the pinned releases carry theirs; any other version must bring its own.
  if [ "$K3S_VERSION" = "$K3S_PINNED_VERSION" ]; then
    K3S_BINARY_SHA256="${K3S_BINARY_SHA256:-$K3S_PINNED_BINARY_SHA256}"
    K3S_INSTALLER_SHA256="${K3S_INSTALLER_SHA256:-$K3S_PINNED_INSTALLER_SHA256}"
  fi
  if [ -z "$K3S_BINARY_SHA256" ] || [ -z "$K3S_INSTALLER_SHA256" ]; then
    die "K3S_VERSION=$K3S_VERSION is not the pinned release ($K3S_PINNED_VERSION): also set K3S_BINARY_SHA256 (the k3s line of the release's sha256sum-amd64.txt) and K3S_INSTALLER_SHA256 (sha256 of install.sh at that tag)"
  fi
  if [ "$ARGOCD_VERSION" = "$ARGOCD_PINNED_VERSION" ]; then
    ARGOCD_MANIFEST_SHA256="${ARGOCD_MANIFEST_SHA256:-$ARGOCD_PINNED_MANIFEST_SHA256}"
  fi
  [ -n "$ARGOCD_MANIFEST_SHA256" ] \
    || die "ARGOCD_VERSION=$ARGOCD_VERSION is not the pinned release ($ARGOCD_PINNED_VERSION): also set ARGOCD_MANIFEST_SHA256 (sha256 of manifests/install.yaml at that tag)"

  command -v nvidia-smi >/dev/null || die "nvidia-smi not found. Use the AWS Deep Learning Base GPU AMI (Ubuntu), or install the NVIDIA driver first."
  local gpu
  gpu="$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | head -n 1)" \
    || die "nvidia-smi cannot reach the driver"
  note "GPU: $gpu"
  if ! printf '%s' "$gpu" | grep -q 'L40S'; then
    if [ "$BISON_SKIP_GPU_CHECK" = "1" ]; then
      warn "not an L40S; continuing because BISON_SKIP_GPU_CHECK=1. The image is built for sm_89 (L40S, RTX 4090)."
    else
      die "expected an NVIDIA L40S (AWS g6e), found: ${gpu:-nothing}. Set BISON_SKIP_GPU_CHECK=1 to continue on another sm_89 card."
    fi
  fi

  if ! command -v nvidia-container-runtime >/dev/null; then
    note "nvidia-container-runtime is missing; installing nvidia-container-toolkit"
    if ! { apt-get update -qq && apt-get install -y -qq nvidia-container-toolkit; }; then
      die "could not install nvidia-container-toolkit. K3s needs nvidia-container-runtime in PATH to run GPU pods."
    fi
  fi

  if [ -z "$BISON_PUBLIC_IP" ]; then BISON_PUBLIC_IP="$(imds public-ipv4)"; fi
  if [ -z "$BISON_PUBLIC_IP" ]; then
    BISON_PUBLIC_IP="$(hostname -I | awk '{print $1}')"
    warn "no public IPv4 from the metadata service; using $BISON_PUBLIC_IP in the URLs below"
  fi
  if [ -z "$GITHUB_USER" ]; then
    GITHUB_USER="$(printf '%s' "$BISON_REPO_URL" | sed -n 's#^https://github\.com/\([^/]*\)/.*#\1#p')"
    GITHUB_USER="${GITHUB_USER:-git}"
  fi
  note "instance: $(imds instance-type) in $(imds placement/region), public address $BISON_PUBLIC_IP"
  note "repository: $BISON_REPO_URL at $BISON_REVISION (checkout: $REPO_DIR)"
  [ -n "$GITHUB_TOKEN" ] || note "no GITHUB_TOKEN: this works only if the repository and the image are public"
}

# ------------------------------------------------------------------------------------------------------ 2. NVMe
setup_nvme() {
  STEP="NVMe mount"
  log "2/10 Instance-store NVMe at $NVME_MOUNT"
  cat > /usr/local/sbin/bison-nvme-mount <<'MOUNT_SCRIPT'
#!/usr/bin/env bash
# Mounts the EC2 instance-store NVMe at the given directory (default /mnt/nvme). Written by bootstrap-g6e.sh.
# The instance store is empty after every stop/start, so an unformatted disk is formatted; a formatted one
# (after a reboot) is mounted as it is. The Deep Learning AMI mounts the disk itself at /opt/dlami/nvme; in that
# case the directory is bind-mounted there instead. Without an instance store the directory stays on the root
# volume, which works but is slower.
#
# The weights directory is handed to uid 10001 every time: both containers of the bison-1 pod run as that user
# and never as root, and Kubernetes does not change the ownership of a hostPath (fsGroup does not apply to it).
# -R also covers what an earlier, root-run init container may have left there.
set -euo pipefail
MOUNT="${1:-/mnt/nvme}"
DLAMI=/opt/dlami/nvme
MODELS_UID=10001

finish() {
  mkdir -p "$MOUNT/bison/models"
  chmod 0755 "$MOUNT/bison" "$MOUNT/bison/models"
  chown -R "$MODELS_UID:$MODELS_UID" "$MOUNT/bison/models"
  echo "bison-nvme: $1; $MOUNT/bison/models belongs to uid $MODELS_UID"
  exit 0
}

mkdir -p "$MOUNT"
if mountpoint -q "$MOUNT"; then finish "$MOUNT is already mounted"; fi

device=""
for link in /dev/disk/by-id/nvme-Amazon_EC2_NVMe_Instance_Storage_*; do
  [ -e "$link" ] || continue
  case "$link" in *-part*) continue ;; esac
  device="$(readlink -f "$link")"
  break
done
if [ -z "$device" ]; then finish "no instance store on this instance; $MOUNT stays on the root volume"; fi

# The AMI's own service may still be setting the disk up: give it up to three minutes before touching the disk.
if [ -d "$DLAMI" ]; then
  for _ in $(seq 1 90); do
    if mountpoint -q "$DLAMI"; then
      mount --bind "$DLAMI" "$MOUNT"
      finish "bound $MOUNT to $DLAMI (mounted by the AMI)"
    fi
    sleep 2
  done
fi

fstype="$(blkid -o value -s TYPE "$device" 2>/dev/null || true)"
mounted_at="$(lsblk -nro MOUNTPOINT "$device" | awk 'NF {print; exit}')"
if [ -n "$mounted_at" ]; then
  mount --bind "$mounted_at" "$MOUNT"
  finish "bound $MOUNT to $mounted_at ($device was already mounted)"
fi
case "$fstype" in
  "")   mkfs.ext4 -q -F -m 0 -L bison-nvme -E lazy_itable_init=1,lazy_journal_init=1 "$device" ;;
  ext4|xfs) ;;
  *)    echo "bison-nvme: $device holds '$fstype', which this script does not manage" >&2; exit 1 ;;
esac
mount -o noatime "$device" "$MOUNT"
finish "mounted $device at $MOUNT"
MOUNT_SCRIPT
  chmod 0755 /usr/local/sbin/bison-nvme-mount

  cat > /etc/systemd/system/bison-nvme.service <<UNIT
[Unit]
Description=Mount the EC2 instance-store NVMe at $NVME_MOUNT (bison-1 weights)
After=local-fs.target
Before=k3s.service

[Service]
Type=oneshot
RemainAfterExit=yes
ExecStart=/usr/local/sbin/bison-nvme-mount $NVME_MOUNT
TimeoutStartSec=300

[Install]
WantedBy=multi-user.target
RequiredBy=k3s.service
UNIT
  systemctl daemon-reload
  systemctl enable bison-nvme.service >/dev/null 2>&1
  # start, not restart: K3s requires this unit, and restarting it would restart K3s on a rerun.
  systemctl start bison-nvme.service || die "the NVMe mount failed: journalctl -u bison-nvme.service"
  # Here too, not only in the unit: on a rerun the unit has already run (it is started, never restarted), and
  # the pod cannot write to a directory that an earlier version of this script left to root.
  mkdir -p "$NVME_MOUNT/bison/models"
  chmod 0755 "$NVME_MOUNT/bison" "$NVME_MOUNT/bison/models"
  chown -R "$BISON_UID:$BISON_UID" "$NVME_MOUNT/bison/models"
  note "$NVME_MOUNT/bison/models belongs to uid $BISON_UID (the pod's user)"
  note "$(df -h --output=source,size,avail,target "$NVME_MOUNT" | tail -n 1)"
  local free_gib
  free_gib="$(df -BG --output=avail "$NVME_MOUNT" | tail -n 1 | tr -dc '0-9')"
  [ "${free_gib:-0}" -ge 100 ] || warn "only ${free_gib:-?} GiB free at $NVME_MOUNT; building the artifact on the node needs about 95 GiB"
}

# ------------------------------------------------------------------------------------------------------- 3. K3s
install_k3s() {
  STEP="K3s"
  log "3/10 K3s $K3S_VERSION"
  # Traefik's read timeout for a whole request, body included, is 60 s by default: too short for a 64 MiB upload
  # on a slow line. K3s applies this file to its bundled Traefik chart.
  mkdir -p /var/lib/rancher/k3s/server/manifests
  cat > /var/lib/rancher/k3s/server/manifests/traefik-config.yaml <<'TRAEFIK'
apiVersion: helm.cattle.io/v1
kind: HelmChartConfig
metadata:
  name: traefik
  namespace: kube-system
spec:
  valuesContent: |-
    additionalArguments:
      - "--entryPoints.web.transport.respondingTimeouts.readTimeout=300s"
      - "--entryPoints.websecure.transport.respondingTimeouts.readTimeout=300s"
TRAEFIK

  # Registry credentials for containerd itself, so that the kubelet and `crictl pull` can fetch a private image
  # without the token ever appearing on a command line.
  local registries_changed=0
  if [ -n "$GITHUB_TOKEN" ]; then
    mkdir -p /etc/rancher/k3s
    local new_registries
    new_registries="$(mktemp)"
    cat > "$new_registries" <<REGISTRIES
configs:
  ghcr.io:
    auth:
      username: "$GITHUB_USER"
      password: "$GITHUB_TOKEN"
REGISTRIES
    if ! cmp -s "$new_registries" /etc/rancher/k3s/registries.yaml 2>/dev/null; then
      install -m 0600 "$new_registries" /etc/rancher/k3s/registries.yaml
      registries_changed=1
    fi
    rm -f "$new_registries"
  fi

  if command -v k3s >/dev/null && k3s --version 2>/dev/null | grep -qF "$K3S_VERSION"; then
    note "k3s $K3S_VERSION is already installed"
    if [ "$registries_changed" = "1" ]; then systemctl restart k3s; else systemctl start k3s; fi
  else
    # Nothing from the network runs as root unverified: the binary and the installer are both fetched from the
    # pinned release tag and held to the SHA-256 values at the top of this script. The installer is told not
    # to download anything itself (INSTALL_K3S_SKIP_DOWNLOAD) and uses the binary that was just verified.
    local tag="${K3S_VERSION//+/%2B}"
    fetch_verified "https://github.com/k3s-io/k3s/releases/download/$tag/k3s" "$K3S_BINARY_SHA256" \
      /usr/local/bin/k3s 0755 || die "no verified k3s $K3S_VERSION binary; nothing was installed"
    fetch_verified "https://raw.githubusercontent.com/k3s-io/k3s/$tag/install.sh" "$K3S_INSTALLER_SHA256" \
      /usr/local/sbin/k3s-install.sh 0700 || die "no verified K3s installer for $K3S_VERSION; nothing was installed"
    note "k3s binary and installer match their pinned SHA-256"
    INSTALL_K3S_SKIP_DOWNLOAD=true INSTALL_K3S_VERSION="$K3S_VERSION" \
      INSTALL_K3S_EXEC="server --write-kubeconfig-mode=0600 --node-label=$NODE_LABEL --tls-san=$BISON_PUBLIC_IP" \
      sh /usr/local/sbin/k3s-install.sh || die "the K3s installer failed"
  fi

  retry 60 5 k get nodes >/dev/null 2>&1 || die "the K3s API did not come up: journalctl -u k3s"
  retry 60 5 k wait --for=condition=Ready node --all --timeout=10s >/dev/null 2>&1 \
    || die "the node did not become Ready: k3s kubectl describe node"
  k label node --all "$NODE_LABEL" --overwrite >/dev/null

  # K3s adds the nvidia runtime to containerd when it finds nvidia-container-runtime at start.
  retry 12 5 grep -q nvidia /var/lib/rancher/k3s/agent/etc/containerd/config.toml \
    || die "K3s did not register the nvidia container runtime. Check that nvidia-container-runtime is in PATH, then: systemctl restart k3s"

  k apply -f - >/dev/null <<'RUNTIMECLASS'
apiVersion: node.k8s.io/v1
kind: RuntimeClass
metadata:
  name: nvidia
handler: nvidia
RUNTIMECLASS
  note "$(k get nodes --no-headers | awk '{print $1, $2, $5}')  runtime class nvidia ready"
}

# ----------------------------------------------------------------------------------------------------- 4. image
prepull_image() {
  STEP="image pre-pull"
  log "4/10 Server image (pulled in the background)"
  local image
  image="$(k kustomize "$REPO_DIR/$OVERLAY" | awk '$1 == "image:" {print $2; exit} $1 == "-" && $2 == "image:" {print $3; exit}')"
  if [ -z "$image" ]; then
    warn "could not read the image from $OVERLAY; the kubelet will pull it later"
    return 0
  fi
  note "$image  (log: /var/log/bison-image-pull.log)"
  nohup k3s crictl pull "$image" > /var/log/bison-image-pull.log 2>&1 &
}

# A published weight artifact in S3 is pulled here, on the host, with the instance role, into the directory the
# pod mounts. The pod cannot do it: it has no route to the instance metadata service, so the instance role is
# not available to it (deploy/k8s/base/networkpolicy.yaml, and the hop limit of 1 in the CloudFormation stack).
# bison.artifact needs only the Python standard library for this. The pulled directory must bring a manifest
# for exactly the artifact the Deployment asks for, and every file is checked against its SHA-256; the pod's
# init container then finds the artifact verified and in place and starts within a second.
overlay_setting() {  # overlay_setting <rendered manifests> <NAME>: a ConfigMap value of the overlay
  printf '%s\n' "$1" | awk -v key="$2:" '$1 == key {gsub(/"/, "", $2); print $2; exit}'
}

prefetch_artifact() {
  [ -n "$BISON_ARTIFACT_S3_URI" ] || return 0
  STEP="weight artifact prefetch"
  note "weights: pulling $BISON_ARTIFACT_S3_URI on the host"
  if ! command -v python3 >/dev/null; then
    warn "python3 is missing, so the artifact is not pulled here; the pod will build it on the node instead"
    return 0
  fi
  if ! command -v s5cmd >/dev/null && ! command -v aws >/dev/null; then
    warn "neither s5cmd nor the AWS CLI is installed, so the artifact is not pulled here; the pod will build it on the node instead"
    return 0
  fi
  local rendered artifact_id precision source_rev
  rendered="$(k kustomize "$REPO_DIR/$OVERLAY")"
  artifact_id="$(overlay_setting "$rendered" BISON_ARTIFACT_ID)"
  precision="$(overlay_setting "$rendered" BISON_PRECISION)"
  source_rev="$(overlay_setting "$rendered" BISON_SOURCE_REV)"
  if [ -z "$artifact_id" ] || [ -z "$precision" ] || [ -z "$source_rev" ]; then
    warn "could not read BISON_ARTIFACT_ID, BISON_PRECISION and BISON_SOURCE_REV from $OVERLAY; not pulling here"
    return 0
  fi
  local status=0
  PYTHONPATH="$REPO_DIR" python3 -m bison.artifact ensure --no-build \
    --model-dir "$NVME_MOUNT/bison/models" --artifact-id "$artifact_id" --precision "$precision" \
    --source-rev "$source_rev" --s3-uri "$BISON_ARTIFACT_S3_URI" --hf-repo "" || status=$?
  # Whatever was written was written by root: hand it to the pod's user.
  chown -R "$BISON_UID:$BISON_UID" "$NVME_MOUNT/bison/models"
  if [ "$status" -eq 0 ]; then
    note "weights: $artifact_id ($precision) is verified and in place"
  else
    warn "the artifact could not be pulled from $BISON_ARTIFACT_S3_URI (exit $status); the pod will build it on the node instead"
  fi
}

# ---------------------------------------------------------------------------------------------------- 5. ArgoCD
install_argocd() {
  STEP="ArgoCD"
  log "5/10 ArgoCD $ARGOCD_VERSION"
  k create namespace argocd --dry-run=client -o yaml | k apply -f - >/dev/null
  # The manifest is downloaded, held to its pinned SHA-256 and applied from the local copy: what gets
  # cluster-admin here is exactly the file that was reviewed.
  local manifest=/var/lib/bison/argocd-install.yaml
  mkdir -p "$(dirname "$manifest")"
  fetch_verified "https://raw.githubusercontent.com/argoproj/argo-cd/$ARGOCD_VERSION/manifests/install.yaml" \
    "$ARGOCD_MANIFEST_SHA256" "$manifest" 0600 || die "no verified ArgoCD $ARGOCD_VERSION manifest; nothing was applied"
  retry 5 10 k apply -n argocd --server-side --force-conflicts -f "$manifest" >/dev/null \
    || die "could not apply the ArgoCD manifests"
  k -n argocd rollout status deployment/argocd-server --timeout=600s >/dev/null
  k -n argocd rollout status deployment/argocd-repo-server --timeout=600s >/dev/null
  k -n argocd rollout status statefulset/argocd-application-controller --timeout=600s >/dev/null
  # The UI, with ArgoCD's self-signed certificate, on a node port. Open it only to administrators.
  k -n argocd patch service argocd-server \
    -p "{\"spec\": {\"type\": \"NodePort\", \"ports\": [{\"port\": 443, \"nodePort\": $ARGOCD_NODEPORT}]}}" >/dev/null
  note "ArgoCD is running; UI on node port $ARGOCD_NODEPORT"
}

# --------------------------------------------------------------------------------------------------- 6. secrets
# Secret values go through process substitution, never through a command line that `ps` would show.
create_secrets() {
  STEP="secrets"
  log "6/10 Secrets"
  k create namespace "$NS" --dry-run=client -o yaml | k apply -f - >/dev/null

  if k -n "$NS" get secret bison-1-secrets >/dev/null 2>&1; then
    note "bison-1-secrets exists and is kept as it is"
  else
    local api_key ui_password
    api_key="${BISON_API_KEY:-$(openssl rand -hex 24)}"
    ui_password="${BISON_UI_PASSWORD:-$(openssl rand -hex 12)}"
    if [ -n "${HF_TOKEN:-}" ]; then
      k -n "$NS" create secret generic bison-1-secrets \
        --from-file=BISON_API_KEY=<(printf '%s' "$api_key") \
        --from-file=BISON_UI_PASSWORD=<(printf '%s' "$ui_password") \
        --from-file=HF_TOKEN=<(printf '%s' "$HF_TOKEN") >/dev/null
    else
      k -n "$NS" create secret generic bison-1-secrets \
        --from-file=BISON_API_KEY=<(printf '%s' "$api_key") \
        --from-file=BISON_UI_PASSWORD=<(printf '%s' "$ui_password") >/dev/null
    fi
    note "generated bison-1-secrets (API key and dashboard password)"
  fi

  if [ -n "$GITHUB_TOKEN" ]; then
    local auth
    auth="$(printf '%s:%s' "$GITHUB_USER" "$GITHUB_TOKEN" | base64 -w0)"
    k -n "$NS" create secret generic bison-1-registry --type=kubernetes.io/dockerconfigjson \
      --from-file=.dockerconfigjson=<(printf '{"auths": {"ghcr.io": {"auth": "%s"}}}' "$auth") \
      --dry-run=client -o yaml | k apply -f - >/dev/null
    k -n argocd create secret generic bison-1-repo \
      --from-file=type=<(printf 'git') \
      --from-file=url=<(printf '%s' "$BISON_REPO_URL") \
      --from-file=username=<(printf '%s' "$GITHUB_USER") \
      --from-file=password=<(printf '%s' "$GITHUB_TOKEN") \
      --dry-run=client -o yaml | k apply -f - >/dev/null
    k -n argocd label secret bison-1-repo argocd.argoproj.io/secret-type=repository --overwrite >/dev/null
    note "registry pull secret and ArgoCD repository credentials are in place"
  fi

  # Per-instance settings that are not in Git. The Deployment reads this ConfigMap after bison-1-config.
  local -a local_settings=()
  [ -n "$BISON_ARTIFACT_S3_URI" ] && local_settings+=("--from-literal=BISON_ARTIFACT_S3_URI=$BISON_ARTIFACT_S3_URI")
  [ -n "$BISON_ARTIFACT_HF_REPO" ] && local_settings+=("--from-literal=BISON_ARTIFACT_HF_REPO=$BISON_ARTIFACT_HF_REPO")
  if [ "${#local_settings[@]}" -gt 0 ]; then
    k -n "$NS" create configmap bison-1-local "${local_settings[@]}" --dry-run=client -o yaml | k apply -f - >/dev/null
    note "bison-1-local: ${local_settings[*]#--from-literal=}"
  fi
}

# ---------------------------------------------------------------------------------------------------- 7. GitOps
apply_root_app() {
  STEP="GitOps root application"
  log "7/10 ArgoCD root application"
  if [ "$BISON_REPO_URL" != "$DEFAULT_REPO_URL" ] || [ "$BISON_REVISION" != "main" ]; then
    warn "repository or revision differ from the defaults. Only the root Application is rewritten here; the"
    warn "Applications under argocd/ in that revision must name the same repository and revision themselves."
  fi
  sed -e "s#$DEFAULT_REPO_URL#$BISON_REPO_URL#g" -e "s#targetRevision: main#targetRevision: $BISON_REVISION#" \
    "$REPO_DIR/argocd/k3s-root-app.yaml" | k apply -n argocd -f - >/dev/null
  note "applied argocd/k3s-root-app.yaml: nvidia-device-plugin, cert-manager and bison-1 now sync from Git"
}

# ------------------------------------------------------------------------------------------------------- 8. TLS
configure_tls() {
  STEP="TLS"
  if [ -z "$BISON_DOMAIN" ] || [ -z "$ACME_EMAIL" ]; then
    log "8/10 TLS: no BISON_DOMAIN and ACME_EMAIL, so Traefik serves its self-signed certificate"
    return 0
  fi
  log "8/10 TLS: Let's Encrypt certificate for $BISON_DOMAIN"
  if ! retry 60 5 k get crd certificates.cert-manager.io >/dev/null 2>&1 \
     || ! retry 60 5 k -n cert-manager rollout status deployment/cert-manager-webhook --timeout=10s >/dev/null 2>&1; then
    warn "cert-manager is not ready; skipping the certificate. Run the script again later to add it."
    return 0
  fi
  # The certificate becomes Traefik's default one, so the Ingress in Git needs no host or tls entry.
  local manifest
  manifest="$(mktemp)"
  cat > "$manifest" <<TLS
apiVersion: cert-manager.io/v1
kind: ClusterIssuer
metadata:
  name: letsencrypt
spec:
  acme:
    server: https://acme-v02.api.letsencrypt.org/directory
    email: "$ACME_EMAIL"
    privateKeySecretRef:
      name: letsencrypt-account-key
    solvers:
      - http01:
          ingress:
            ingressClassName: traefik
---
apiVersion: cert-manager.io/v1
kind: Certificate
metadata:
  name: bison-1-tls
  namespace: kube-system
spec:
  secretName: bison-1-tls
  dnsNames:
    - "$BISON_DOMAIN"
  issuerRef:
    kind: ClusterIssuer
    name: letsencrypt
---
apiVersion: traefik.io/v1alpha1
kind: TLSStore
metadata:
  name: default
  namespace: kube-system
spec:
  defaultCertificate:
    secretName: bison-1-tls
TLS
  if ! retry 6 10 k apply -f "$manifest" >/dev/null; then
    rm -f "$manifest"
    warn "could not create the certificate resources; run the script again later"
    return 0
  fi
  rm -f "$manifest"
  if k -n kube-system wait --for=condition=Ready certificate/bison-1-tls --timeout=300s >/dev/null 2>&1; then
    note "certificate issued for $BISON_DOMAIN"
  else
    warn "the certificate is not issued yet. $BISON_DOMAIN must resolve to $BISON_PUBLIC_IP and port 80 must be"
    warn "reachable from the internet; cert-manager keeps trying and Traefik picks the certificate up by itself."
  fi
}

# ------------------------------------------------------------------------------------------------------ 9. wait
follow_init_logs() {  # prints the weights init container's progress as soon as it has any
  while true; do
    k -n "$NS" logs -f deployment/bison-1 -c weights --tail=-1 2>/dev/null | sed 's/^/    weights | /' && return 0
    sleep 5
  done
}

pod_status() {
  k -n "$NS" get pods -l app.kubernetes.io/component=server --no-headers 2>/dev/null | awk '{print $1, $2, $3}' | head -n 1
}

wait_ready() {
  STEP="waiting for bison-1"
  log "9/10 Waiting for bison-1 (up to $((BISON_WAIT_SECONDS / 60)) min; the first start downloads or builds the weights)"
  follow_init_logs &
  LOG_FOLLOWER_PID=$!
  local start=$SECONDS last_report=0 ready status
  while true; do
    ready="$(k -n "$NS" get deployment bison-1 -o jsonpath='{.status.readyReplicas}' 2>/dev/null || true)"
    [ "${ready:-0}" = "1" ] && break
    if [ $((SECONDS - start)) -ge "$BISON_WAIT_SECONDS" ]; then
      k -n "$NS" get pods -o wide || true
      k -n "$NS" describe pods -l app.kubernetes.io/component=server | tail -n 40 || true
      k -n argocd get applications || true
      die "bison-1 is not ready after $BISON_WAIT_SECONDS s. See the pod description above; logs: k3s kubectl -n $NS logs deployment/bison-1 --all-containers"
    fi
    if [ $((SECONDS - last_report)) -ge 30 ]; then
      last_report=$SECONDS
      status="$(pod_status)"
      note "$(( (SECONDS - start) / 60 )) min: ${status:-no pod yet (ArgoCD is syncing)}"
    fi
    sleep 5
  done
  stop_log_follower
  note "bison-1 is Ready after $(( (SECONDS - start) / 60 )) min $(( (SECONDS - start) % 60 )) s"

  # The Ingress follows the Deployment (sync wave 1), then the PostSync smoke Job runs.
  local health="" sync=""
  for _ in $(seq 1 60); do
    health="$(k -n argocd get application bison-1 -o jsonpath='{.status.health.status}' 2>/dev/null || true)"
    sync="$(k -n argocd get application bison-1 -o jsonpath='{.status.sync.status}' 2>/dev/null || true)"
    [ "$health" = "Healthy" ] && [ "$sync" = "Synced" ] && break
    sleep 5
  done
  note "ArgoCD application bison-1: ${sync:-unknown}, ${health:-unknown}"
}

run_smoke() {
  STEP="smoke test"
  if [ "$BISON_SKIP_SMOKE" = "1" ]; then
    note "smoke test skipped (BISON_SKIP_SMOKE=1)"
    return 0
  fi
  # The public entry is checked through the node's own address, with Traefik's certificate unverified.
  BISON_PUBLIC_URL="https://$(hostname -I | awk '{print $1}')" BISON_SMOKE_INSECURE=1 KUBECTL="k3s kubectl" \
    bash "$REPO_DIR/deploy/smoke-test.sh" || die "the smoke test failed"
}

# --------------------------------------------------------------------------------------------------- 10. summary
secret_value() {  # secret_value <namespace> <secret> <key>
  k -n "$1" get secret "$2" -o "jsonpath={.data.$3}" 2>/dev/null | base64 -d 2>/dev/null || true
}

print_summary() {
  STEP="summary"
  local host api_key ui_password argocd_password curl_flag=""
  host="${BISON_DOMAIN:-$BISON_PUBLIC_IP}"
  [ -n "$BISON_DOMAIN" ] && [ -n "$ACME_EMAIL" ] || curl_flag=" -k"
  api_key="$(secret_value "$NS" bison-1-secrets BISON_API_KEY)"
  ui_password="$(secret_value "$NS" bison-1-secrets BISON_UI_PASSWORD)"
  argocd_password="$(secret_value argocd argocd-initial-admin-secret password)"

  umask 077
  cat > "$CREDENTIALS_FILE" <<CREDENTIALS
BISON_DASHBOARD_URL=https://$host/
BISON_API_URL=https://$host/v1/systemone
BISON_API_KEY=$api_key
BISON_UI_PASSWORD=$ui_password
ARGOCD_URL=https://$BISON_PUBLIC_IP:$ARGOCD_NODEPORT
ARGOCD_USER=admin
ARGOCD_PASSWORD=$argocd_password
CREDENTIALS

  log "10/10 bison-1 is live"
  cat <<SUMMARY

  Dashboard   https://$host/
              password: $ui_password   (any user name)
  API         https://$host/v1/systemone
              key: $api_key
  ArgoCD      https://$BISON_PUBLIC_IP:$ARGOCD_NODEPORT   (user admin, password $argocd_password)

  Try it:
    curl$curl_flag https://$host/v1/systemone \\
      -H "Authorization: Bearer $api_key" -H "Content-Type: application/json" \\
      -d '{"state": "I love you", "questions": {"sentiment": {"type": "choice", "instructions": "Is this positive or negative?", "criteria": {"positive": "A positive feeling", "negative": "A negative feeling"}}}}'

  The same values are in $CREDENTIALS_FILE (readable by root only).
SUMMARY
  if [ -n "$curl_flag" ]; then
    echo "  The certificate is Traefik's self-signed one: browsers warn, curl needs -k. Set BISON_DOMAIN and"
    echo "  ACME_EMAIL and run this script again for a Let's Encrypt certificate."
  fi
  echo "  The security group must allow 443 (API and dashboard) and $ARGOCD_NODEPORT (ArgoCD, administrators only)."
}

main() {
  preflight
  setup_nvme
  install_k3s
  prepull_image
  prefetch_artifact
  install_argocd
  create_secrets
  apply_root_app
  configure_tls
  wait_ready
  run_smoke
  print_summary
}

main "$@"
