# Publishes the bison-1 playground and API on the internet through Tailscale Funnel, behind a password and an API key.
#
#   powershell -File scripts/bison_public.ps1            start the server and the funnel, print URL, password and API key
#   powershell -File scripts/bison_public.ps1 status     what is published now
#   powershell -File scripts/bison_public.ps1 stop       close the funnel, stop the playground, free the GPU
#
# Needs Tailscale on this machine with Funnel allowed for it. The funnel uses its own HTTPS port (8443, 443 and 10000
# are the ports Funnel offers), so other things this machine already serves stay as they are. TLS ends on this
# machine. The password (browser) and the API key (POST /v1/systemone) are created once and kept in .env
# (git-ignored); delete a line there to get a new value.
param(
    [ValidateSet("start", "stop", "status")][string]$Action = "start",
    [int]$HttpsPort = 8443
)
$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
$envFile = Join-Path $root ".env"

function Get-Secret([string]$Name) {
    # The value of $Name in .env; created there when missing.
    if (Test-Path $envFile) {
        $hit = Select-String -Path $envFile -Pattern "^$Name=(.+)$" | Select-Object -First 1
        if ($hit) { return $hit.Matches[0].Groups[1].Value.Trim() }
    }
    $bytes = New-Object byte[] 18
    [System.Security.Cryptography.RandomNumberGenerator]::Create().GetBytes($bytes)
    $value = [Convert]::ToBase64String($bytes).Replace("+", "-").Replace("/", "_")
    Add-Content -Path $envFile -Value "$Name=$value" -Encoding ascii
    return $value
}

function Get-PublicUrl {
    $name = (tailscale status --json | ConvertFrom-Json).Self.DNSName.TrimEnd(".")
    if ($HttpsPort -eq 443) { return "https://$name/" }
    return "https://${name}:$HttpsPort/"
}

Push-Location $root
try {
    if ($Action -eq "status") {
        tailscale funnel status
        docker compose ps bison-ui
        return
    }
    if ($Action -eq "stop") {
        tailscale funnel --https=$HttpsPort off
        docker compose stop bison-ui
        Write-Host "Funnel on port $HttpsPort closed, playground stopped."
        return
    }

    $password = Get-Secret "BISON_UI_PASSWORD"
    $key = Get-Secret "BISON_API_KEY"

    docker compose up -d --force-recreate bison-ui
    if ($LASTEXITCODE -ne 0) { throw "docker compose up failed" }

    $auth = @{ Authorization = "Basic " + [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes("bison:$password")) }
    $ready = $false
    foreach ($i in 1..90) {
        try {
            $info = Invoke-RestMethod -Uri "http://127.0.0.1:8010/api/info" -Headers $auth -TimeoutSec 5
            if ($info.error) { throw "the model did not load: $($info.error)" }
            if ($info.ready) { $ready = $true; break }
        } catch [System.Net.WebException] { }
        Start-Sleep -Seconds 2
    }
    if (-not $ready) { throw "the playground did not come up; see: docker compose logs bison-ui" }

    tailscale funnel --bg --https=$HttpsPort http://127.0.0.1:8010
    if ($LASTEXITCODE -ne 0) { throw "tailscale funnel failed" }

    Write-Host ""
    $url = Get-PublicUrl
    Write-Host "bison-1 is public:"
    Write-Host "  page      $url"
    Write-Host "  user      anything (for example: bison)"
    Write-Host "  password  $password"
    Write-Host "  API       POST ${url}v1/systemone"
    Write-Host "  API key   $key   (header: Authorization: Bearer KEY)"
    Write-Host "  client    python scripts/bison_client.py --url $($url.TrimEnd('/')) --key KEY --ask `"...`" [--image FILE]"
    Write-Host "Stop it with: powershell -File scripts/bison_public.ps1 stop"
}
finally {
    Pop-Location
}
