# First-run setup for Arabic Lecture Transcriber.
# Made by Ahmad Shams - itcmahmad@gmail.com
#
# 1. Downloads portable Python 3.12 into .\python (checked against its SHA-256).
# 2. Installs pip into it.
# 3. Hands over to app\setup_deps.py for the packages and the model.
# Safe to run again: every step is skipped once done, downloads resume.

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'

$root   = Split-Path -Parent $PSScriptRoot
$pyDir  = Join-Path $root 'python'
$pyExe  = Join-Path $pyDir 'python.exe'
$pyUrl  = 'https://www.python.org/ftp/python/3.12.10/python-3.12.10-embed-amd64.zip'
$pyHash = '4ACBED6DD1C744B0376E3B1CF57CE906F9DC9E95E68824584C8099A63025A3C3'

Write-Host ''
Write-Host '============================================================'
Write-Host ' Arabic Lecture Transcriber - first-run setup'
Write-Host ' Made by Ahmad Shams - itcmahmad@gmail.com'
Write-Host ' This downloads about 3 to 4.5 GB once. Keep this window open.'
Write-Host '============================================================'
Write-Host ''

if (-not [Environment]::Is64BitOperatingSystem) { throw 'A 64-bit Windows is required.' }

if (-not (Test-Path $pyExe)) {
    Write-Host '[1/4] Downloading portable Python 3.12 (11 MB)...'
    $zip = Join-Path $root 'python-embed.zip'
    & curl.exe -L --fail --retry 5 --retry-delay 3 -o $zip $pyUrl
    if ($LASTEXITCODE -ne 0) { throw 'Could not download Python.' }
    if ((Get-FileHash $zip -Algorithm SHA256).Hash -ne $pyHash) {
        Remove-Item $zip -Force
        throw 'The Python download is damaged (checksum mismatch). Run Start.bat again.'
    }
    New-Item -ItemType Directory -Force $pyDir | Out-Null
    Expand-Archive $zip $pyDir -Force
    Remove-Item $zip -Force
    # Let the portable Python use its own site-packages and find the app folder.
    Set-Content (Join-Path $pyDir 'python312._pth') -Encoding ascii -Value "python312.zip`r`n.`r`nLib\site-packages`r`n..\app`r`nimport site"
} else {
    Write-Host '[1/4] Portable Python already present.'
}

if (-not (Test-Path (Join-Path $pyDir 'Lib\site-packages\pip'))) {
    Write-Host '[2/4] Installing pip...'
    $getPip = Join-Path $pyDir 'get-pip.py'
    & curl.exe -L --fail --retry 5 --retry-delay 3 -o $getPip 'https://bootstrap.pypa.io/get-pip.py'
    if ($LASTEXITCODE -ne 0) { throw 'Could not download pip.' }
    & $pyExe $getPip --no-warn-script-location --no-cache-dir --disable-pip-version-check
    if ($LASTEXITCODE -ne 0) { throw 'Could not install pip.' }
    Remove-Item $getPip -Force
} else {
    Write-Host '[2/4] pip already present.'
}

& $pyExe (Join-Path $root 'app\setup_deps.py')
exit $LASTEXITCODE
