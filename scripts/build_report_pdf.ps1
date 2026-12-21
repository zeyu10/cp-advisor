# Build report/main.tex with the XeLaTeX -> BibTeX -> XeLaTeX -> XeLaTeX chain.
# Cleans stale auxiliary files first (a leftover main.bbl from a different
# bibliography style such as APACite breaks the first XeLaTeX pass).
#
# Usage (from the repository root):
#   powershell -ExecutionPolicy Bypass -File scripts\build_report_pdf.ps1
param(
    [string]$ReportDir = (Join-Path (Split-Path -Parent $PSScriptRoot) "report"),
    [switch]$KeepAux
)
$ErrorActionPreference = "Stop"
Push-Location $ReportDir
try {
    foreach ($ext in "aux", "bbl", "blg", "log", "out", "toc", "lof", "lot", "xdv", "synctex.gz") {
        Get-ChildItem -Filter "main.$ext" -ErrorAction SilentlyContinue | Remove-Item -Force
    }
    function Run-Step([string]$label, [string]$exe, [string[]]$arguments) {
        Write-Host "== $label =="
        & $exe @arguments *> $null
        $code = $LASTEXITCODE
        if ($code -ne 0) {
            Write-Host "$label failed with exit code $code. Errors from log:"
            if (Test-Path "main.log") { Select-String -Path "main.log" -Pattern "^!" -Context 0,2 | Select-Object -First 5 | ForEach-Object { $_.Line; $_.Context.PostContext } }
            throw "$label failed"
        }
    }
    Run-Step "xelatex (pass 1)" "xelatex" @("-interaction=nonstopmode", "main.tex")
    Run-Step "bibtex" "bibtex" @("main")
    Run-Step "xelatex (pass 2)" "xelatex" @("-interaction=nonstopmode", "main.tex")
    Run-Step "xelatex (pass 3)" "xelatex" @("-interaction=nonstopmode", "main.tex")

    $log = Get-Content "main.log" -Raw
    $errors = ([regex]::Matches($log, "(?m)^!")).Count
    $overfull = ([regex]::Matches($log, "Overfull \\hbox")).Count
    $undef = ([regex]::Matches($log, "undefined")).Count
    $pages = ([regex]::Match($log, "Output written on main\.pdf \((\d+) pages")).Groups[1].Value
    Write-Host "OK: main.pdf written ($pages pages); errors=$errors, undefined=$undef, overfull-hbox=$overfull"
    if (-not $KeepAux) {
        foreach ($ext in "aux", "blg", "log", "out", "toc", "lof", "lot", "xdv", "synctex.gz") {
            Get-ChildItem -Filter "main.$ext" -ErrorAction SilentlyContinue | Remove-Item -Force
        }
    }
} finally {
    Pop-Location
}
