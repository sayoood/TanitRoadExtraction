# Isolated headless Google Colab CLI wrapper (fambouzouraa@gmail.com) for TanitRoadExtraction.
# Uses a dedicated session config (~/.config/colab-cli/sessions_roadext.json) so other active Colab sessions are untouched.
param(
    [Parameter(ValueFromRemainingArguments=$true)]
    [string[]]$ColabArgs
)

$Root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$env:PYTHONPATH = Join-Path $Root "colab\win_shims"
$env:PYTHONUTF8 = "1"
$Cfg = Join-Path $env:USERPROFILE ".config\colab-cli\sessions_roadext.json"

& "C:\Users\Admin\venvs\colab\Scripts\colab.exe" --config $Cfg @ColabArgs
