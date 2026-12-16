# Sync lightweight local repository tarball cleanly to Colab /content/tanit_roadext/repo
$Root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$env:PYTHONPATH = Join-Path $Root "colab\win_shims"
$env:PYTHONUTF8 = "1"
$Cfg = Join-Path $env:USERPROFILE ".config\colab-cli\sessions_roadext.json"
$Colab = "C:\Users\Admin\venvs\colab\Scripts\colab.exe"
$TarPath = Join-Path $env:TEMP "tanitroad_src.tar.gz"

if (Test-Path $TarPath) { Remove-Item $TarPath -Force }
Push-Location $Root
tar --exclude=.git --exclude=__pycache__ --exclude=evidence --exclude=paper/*.pdf -czf $TarPath tanitroad scripts tests pyproject.toml
Pop-Location

& $Colab --config $Cfg upload -s tanit_roadext $TarPath /content/tanitroad_src.tar.gz
$unpack = "import tarfile, pathlib; dst = pathlib.Path('/content/tanit_roadext/repo'); dst.mkdir(parents=True, exist_ok=True); tarfile.open('/content/tanitroad_src.tar.gz').extractall(dst); print('SYNCED_REPO_OK:', sorted([p.name for p in dst.iterdir()]))"
$unpack | & $Colab --config $Cfg exec -s tanit_roadext --timeout 60
