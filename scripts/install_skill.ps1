# Install the `paper-orchestra` skill for every local agent harness.
# Canonical copy: <repo>/skills/paper-orchestra. Each target gets a directory junction,
# so `git pull` updates all harnesses at once. Existing non-junction folders are left alone.
param(
    [string[]]$Targets = @(
        "$HOME\.agents\skills",      # Antigravity + CodexHost skill library (all external harnesses)
        "$HOME\.codex\skills",       # Codex
        "$HOME\.claude\skills",      # Claude Code
        "$HOME\.pi\agent\skills",    # Pi
        "$HOME\.dsh\skills"          # DeepSeek Harness
    )
)
$ErrorActionPreference = "Stop"
$source = Join-Path (Split-Path -Parent $PSScriptRoot) "skills\paper-orchestra"
if (-not (Test-Path (Join-Path $source "SKILL.md"))) { throw "SKILL.md not found in $source" }

foreach ($root in $Targets) {
    New-Item -ItemType Directory -Force $root | Out-Null
    $link = Join-Path $root "paper-orchestra"
    if (Test-Path $link) {
        $item = Get-Item $link -Force
        if ($item.LinkType -eq "Junction" -or $item.LinkType -eq "SymbolicLink") {
            Remove-Item $link -Force
        } else {
            Write-Warning "Skipping $link (a real folder exists; remove it to use the junction)."
            continue
        }
    }
    New-Item -ItemType Junction -Path $link -Target $source | Out-Null
    Write-Output "linked $link -> $source"
}
