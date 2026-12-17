$ErrorActionPreference = 'Stop'
$address = 'http://127.0.0.1:8765/'
function Test-KestrelDashboard {
    try {
        return (Invoke-WebRequest -Uri $address -UseBasicParsing -TimeoutSec 2).Content.Contains('Kestrel · PPO')
    } catch { return $false }
}
if (-not (Test-KestrelDashboard)) {
    $script = Join-Path $PSScriptRoot 'bots/rl/kestrel_bot/monitor.py'
    $server = Start-Process -FilePath python -ArgumentList ('"' + $script + '"') -WorkingDirectory $PSScriptRoot -WindowStyle Hidden -PassThru
    for ($attempt = 0; $attempt -lt 10; $attempt++) {
        Start-Sleep -Milliseconds 500
        if (Test-KestrelDashboard) { break }
        if ($server.HasExited) { throw 'Check Python and port 8765.' }
    }
    if (-not (Test-KestrelDashboard)) { throw 'Dashboard unavailable.' }
    Write-Output "Kestrel dashboard PID $($server.Id)"
}
Start-Process $address
