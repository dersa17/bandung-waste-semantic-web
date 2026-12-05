<#
.SYNOPSIS
  Menjalankan server lokal Apache Jena Fuseki 2.4.1 dengan konfigurasi proyek (fuseki/config.ttl).
.DESCRIPTION
  Skrip ini menyetel FUSEKI_HOME dan FUSEKI_BASE agar Fuseki 2.4.1 dapat dijalankan
  langsung dari folder akar repositori tanpa mengubah berkas konfigurasi bawaan Fuseki.
  Data tersimpan persisten di fuseki/databases/bandung_waste.
.EXAMPLE
  .\scripts\start_fuseki.ps1
  .\scripts\start_fuseki.ps1 -FusekiHome "D:\apache-jena-fuseki-2.4.1" -Port 3030
#>
param(
    [string]$FusekiHome = "D:\apache-jena-fuseki-2.4.1",
    [int]$Port = 3030
)

$ErrorActionPreference = "Stop"

# Pastikan lokasi instalasi Apache Jena Fuseki dan berkas JAR tersedia
$RepoRoot = Split-Path -Parent $PSScriptRoot
$FusekiJar = Join-Path $FusekiHome "fuseki-server.jar"
$ConfigPath = Join-Path $RepoRoot "fuseki\config.ttl"
$DbDir = Join-Path $RepoRoot "fuseki\databases\bandung_waste"

if (-not (Test-Path $FusekiJar)) {
    Write-Error "fuseki-server.jar tidak ditemukan di '$FusekiJar'. Sesuaikan parameter -FusekiHome."
    exit 1
}
if (-not (Test-Path $ConfigPath)) {
    Write-Error "Berkas konfigurasi tidak ditemukan di '$ConfigPath'."
    exit 1
}

# Pastikan folder penyimpanan TDB persisten sudah dibuat
New-Item -ItemType Directory -Force -Path $DbDir | Out-Null

# Setel variabel lingkungan Fuseki agar aset web UI (webapp/) dan shiro.ini tetap terbaca
$env:FUSEKI_HOME = $FusekiHome
$env:FUSEKI_BASE = Join-Path $FusekiHome "run"

Write-Host "==================================================================" -ForegroundColor Cyan
Write-Host " Menjalankan Apache Jena Fuseki 2.4.1 (Bandung Waste Semantic Web)" -ForegroundColor Cyan
Write-Host "==================================================================" -ForegroundColor Cyan
Write-Host "  FUSEKI_HOME : $env:FUSEKI_HOME"
Write-Host "  Config      : $ConfigPath"
Write-Host "  Database    : $DbDir"
Write-Host "  Web UI      : http://localhost:$Port/"
Write-Host "  SPARQL      : http://localhost:$Port/bandung_waste/query"
Write-Host "  (Tekan Ctrl+C untuk menghentikan server)"
Write-Host ""

# Jalankan dari root repo agar path relatif tdb:location pada config.ttl konsisten
Push-Location $RepoRoot
try {
    # Setel http.agent agar permintaan SERVICE lintas-server membawa User-Agent yang sopan
    & java -Xmx1200M `
        "-Dhttp.agent=BandungWasteSemanticWeb/1.0 (Capstone IN264 Maranatha)" `
        -jar $FusekiJar `
        --port=$Port `
        --config=$ConfigPath
}
finally {
    Pop-Location
}
