#!/usr/bin/env bash
# EC2 user data for a fresh g6e instance: clones this repository and runs deploy/bootstrap-g6e.sh unattended.
#
# Two ways to use it:
#   * deploy/cloudformation/bison-g6e.yaml writes /etc/bison/bootstrap.env, clones the repository and runs this
#     file from the checkout; the stack then waits for the signal sent at the end.
#   * by hand: paste this file as the instance's user data (Advanced details > User data), with the settings
#     below filled in or supplied through /etc/bison/bootstrap.env. Public repositories need no token.
#
# Settings (environment, or KEY=VALUE lines in /etc/bison/bootstrap.env):
#   BISON_REPO_URL, BISON_REVISION   what to clone (defaults: this repository, main)
#   BISON_SECRET_ARN    an AWS Secrets Manager secret holding a JSON object. Its keys become settings; the ones
#                       that matter are GITHUB_TOKEN, GITHUB_USER, HF_TOKEN, BISON_API_KEY, BISON_UI_PASSWORD.
#                       After a successful bootstrap the URLs and passwords are written back to it.
#   BISON_INSTANCE_ROLE, BISON_BOOTSTRAP_POLICY_ARN
#                       the instance's IAM role and the managed policy that gives it the secret. When both are
#                       set, the policy is detached from the role as the last step: from then on nothing on the
#                       instance can read or change the secret. A later run of this file works without it.
#   CFN_STACK_NAME, CFN_RESOURCE     when set, the CloudFormation resource to signal with the outcome
#   plus everything deploy/bootstrap-g6e.sh reads (BISON_DOMAIN, ACME_EMAIL, BISON_ARTIFACT_S3_URI, ...)
#
# Log: /var/log/bison-bootstrap.log. To run it again: sudo bash /opt/bison/repo/deploy/g6e-userdata.sh
set -uo pipefail

LOG=/var/log/bison-bootstrap.log
ENV_FILE=/etc/bison/bootstrap.env
DONE_FILE=/etc/bison/bootstrap.done
REPO_DIR=/opt/bison/repo
CREDENTIALS_FILE=/root/bison-1-credentials.txt

# The log ends with the generated passwords, so it is root-only and not copied to cloud-init's world-readable
# output log.
echo "bison-1 bootstrap: logging to $LOG (follow it with: sudo tail -f $LOG)"
touch "$LOG" && chmod 600 "$LOG"
exec >> "$LOG" 2>&1
echo "=== bison-1 user data, $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="

# The settings file holds text that came from outside (CloudFormation parameters), so it is not sourced: each
# KEY=VALUE line is taken literally, and nothing in a value is expanded or run by the shell.
load_settings() {
  local line key value
  while IFS= read -r line || [ -n "$line" ]; do
    case "$line" in ''|'#'*) continue ;; esac
    key="${line%%=*}"
    value="${line#*=}"
    if [ "$key" = "$line" ] || ! [[ "$key" =~ ^[A-Z][A-Z0-9_]*$ ]]; then
      echo "ignoring a line of $1 that is not KEY=VALUE"
      continue
    fi
    export "$key=$value"
  done < "$1"
}
if [ -f "$ENV_FILE" ]; then load_settings "$ENV_FILE"; fi
export BISON_REPO_URL="${BISON_REPO_URL:-https://github.com/asafb2k/system_one_models_serving.git}"
export BISON_REVISION="${BISON_REVISION:-main}"
BISON_SECRET_ARN="${BISON_SECRET_ARN:-}"
BISON_INSTANCE_ROLE="${BISON_INSTANCE_ROLE:-}"
BISON_BOOTSTRAP_POLICY_ARN="${BISON_BOOTSTRAP_POLICY_ARN:-}"
CFN_STACK_NAME="${CFN_STACK_NAME:-}"
CFN_RESOURCE="${CFN_RESOURCE:-}"
export HOME="${HOME:-/root}"

imds() {
  local token
  token="$(curl -fsS -m 2 -X PUT -H 'X-aws-ec2-metadata-token-ttl-seconds: 300' \
    http://169.254.169.254/latest/api/token 2>/dev/null)" || return 0
  curl -fsS -m 2 -H "X-aws-ec2-metadata-token: $token" "http://169.254.169.254/latest/meta-data/$1" 2>/dev/null || true
}

AWS_REGION="${AWS_REGION:-$(imds placement/region)}"
export AWS_REGION AWS_DEFAULT_REGION="$AWS_REGION"

signal() {  # signal SUCCESS|FAILURE: tells the CloudFormation stack how the bootstrap ended
  [ -n "$CFN_STACK_NAME" ] && [ -n "$CFN_RESOURCE" ] || return 0
  aws cloudformation signal-resource --region "$AWS_REGION" --stack-name "$CFN_STACK_NAME" \
    --logical-resource-id "$CFN_RESOURCE" --unique-id "$(imds instance-id)" --status "$1" \
    || echo "could not signal CloudFormation ($1)"
}

fail() {
  echo "FAILED: $*"
  echo "See $LOG on the instance."
  signal FAILURE
  exit 1
}

# The network can lag a few seconds behind the first boot.
for _ in $(seq 1 60); do
  curl -fsS -m 5 -o /dev/null https://github.com && break
  sleep 5
done

export DEBIAN_FRONTEND=noninteractive
command -v git >/dev/null || { apt-get update -qq && apt-get install -y -qq git; } || fail "could not install git"
command -v python3 >/dev/null || fail "python3 is missing"
if ! command -v aws >/dev/null && { [ -n "$BISON_SECRET_ARN" ] || [ -n "$CFN_STACK_NAME" ]; }; then
  snap install aws-cli --classic || fail "the AWS CLI is missing and could not be installed"
fi

# Settings from Secrets Manager: every string value of the JSON object becomes an environment variable,
# unless the environment already sets it. The values are written shell-quoted (shlex.quote), which is what makes
# this one file safe to source.
secret_access=0
if [ -n "$BISON_SECRET_ARN" ]; then
  secret_env="$(mktemp)"
  chmod 600 "$secret_env"
  if aws secretsmanager get-secret-value --region "$AWS_REGION" --secret-id "$BISON_SECRET_ARN" \
      --query SecretString --output text \
    | python3 -c '
import json, os, re, shlex, sys
for key, value in json.load(sys.stdin).items():
    if re.fullmatch(r"[A-Z][A-Z0-9_]*", key) and isinstance(value, str) and value and not os.environ.get(key):
        print(f"export {key}={shlex.quote(value)}")
' > "$secret_env"; then
    secret_access=1
    # shellcheck disable=SC1090
    . "$secret_env"
    rm -f "$secret_env"
  elif [ -f "$DONE_FILE" ]; then
    # An earlier run finished and gave up the instance's access to the secret, as intended. Everything a rerun
    # needs is already on the instance: the Kubernetes Secrets and the registry credentials of K3s.
    rm -f "$secret_env"
    echo "the secret is no longer readable from this instance (access was dropped after the first bootstrap);"
    echo "continuing with what is already configured here"
  else
    rm -f "$secret_env"
    fail "could not read the secret $BISON_SECRET_ARN"
  fi
fi

# The checkout. When this file already runs from one (the CloudFormation path), it is used as it is.
SELF_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ -f "$SELF_DIR/bootstrap-g6e.sh" ] && [ -f "$SELF_DIR/../argocd/k3s-root-app.yaml" ]; then
  REPO_DIR="$(cd "$SELF_DIR/.." && pwd)"
else
  git_auth=()
  if [ -n "${GITHUB_TOKEN:-}" ]; then
    # Sent as a header for this command only, so the token is not stored in the checkout's configuration.
    git_auth=(-c "http.extraHeader=Authorization: Basic $(printf 'x-access-token:%s' "$GITHUB_TOKEN" | base64 -w0)")
  fi
  rm -rf "$REPO_DIR"
  mkdir -p "$(dirname "$REPO_DIR")"
  git "${git_auth[@]}" clone --quiet --depth 1 --branch "$BISON_REVISION" "$BISON_REPO_URL" "$REPO_DIR" \
    || fail "could not clone $BISON_REPO_URL at $BISON_REVISION (a private repository needs GITHUB_TOKEN)"
fi
echo "repository: $REPO_DIR at $(git -C "$REPO_DIR" rev-parse --short HEAD 2>/dev/null || echo unknown)"

bash "$REPO_DIR/deploy/bootstrap-g6e.sh" || fail "deploy/bootstrap-g6e.sh failed"

# Keep the outcome where the operator can read it without logging in to the instance: the URLs and passwords
# are merged into the secret (the tokens already in it stay).
if [ "$secret_access" = "1" ] && [ -f "$CREDENTIALS_FILE" ]; then
  merged="$(mktemp)"
  chmod 600 "$merged"
  if aws secretsmanager get-secret-value --region "$AWS_REGION" --secret-id "$BISON_SECRET_ARN" \
        --query SecretString --output text \
      | python3 -c '
import json, sys
secret = json.load(sys.stdin)
for line in open(sys.argv[1], encoding="utf-8"):
    key, sep, value = line.rstrip("\n").partition("=")
    if sep and key:
        secret[key] = value
json.dump(secret, sys.stdout)
' "$CREDENTIALS_FILE" > "$merged" \
     && aws secretsmanager put-secret-value --region "$AWS_REGION" --secret-id "$BISON_SECRET_ARN" \
          --secret-string "file://$merged" >/dev/null; then
    echo "URLs and passwords written to the secret $BISON_SECRET_ARN"
  else
    echo "could not update the secret; the values are in $CREDENTIALS_FILE on the instance"
  fi
  rm -f "$merged"
fi

# The last use of the secret is behind us: give up the access. The instance role keeps what it needs to run
# (Session Manager, the stack signal, read access to the artifact bucket) and loses every Secrets Manager action,
# so nothing on the model server's host can read or replace the API key, the passwords or the tokens afterwards.
if [ "$secret_access" = "1" ] && [ -n "$BISON_INSTANCE_ROLE" ] && [ -n "$BISON_BOOTSTRAP_POLICY_ARN" ]; then
  detached=0
  for _ in 1 2 3 4 5; do
    if aws iam detach-role-policy --role-name "$BISON_INSTANCE_ROLE" --policy-arn "$BISON_BOOTSTRAP_POLICY_ARN"; then
      detached=1
      break
    fi
    sleep 5
  done
  if [ "$detached" != "1" ]; then
    echo "The instance can still read its secret. Detach the policy by hand:"
    echo "  aws iam detach-role-policy --role-name $BISON_INSTANCE_ROLE --policy-arn $BISON_BOOTSTRAP_POLICY_ARN"
    fail "could not detach $BISON_BOOTSTRAP_POLICY_ARN from the role $BISON_INSTANCE_ROLE"
  fi
  echo "bootstrap access to the secret dropped: $BISON_BOOTSTRAP_POLICY_ARN is detached from $BISON_INSTANCE_ROLE"
fi
mkdir -p "$(dirname "$DONE_FILE")"
date -u +%Y-%m-%dT%H:%M:%SZ > "$DONE_FILE"

signal SUCCESS
echo "=== bison-1 bootstrap finished, $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
