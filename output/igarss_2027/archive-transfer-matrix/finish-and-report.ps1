$ErrorActionPreference = 'Stop'
$root = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../../..')).Path
Set-Location -LiteralPath $root
$python = Join-Path $root '.venv/Scripts/python.exe'
$task = 'AI-ForestWatch IGARSS serial training'
while ((Get-ScheduledTask -TaskName $task).State -eq 'Running') { Start-Sleep -Seconds 5 }
$statusPath = Join-Path $PSScriptRoot 'queue-status.json'
$status = Get-Content -Raw -LiteralPath $statusPath | ConvertFrom-Json
if ($status.state -ne 'finished') {
    $run = Start-Process -FilePath $python -ArgumentList @('-B','-u','-m','research.igarss_2027.paired_transfer.archive_matrix','run','--hours','inf') -WorkingDirectory $root -WindowStyle Hidden -RedirectStandardOutput (Join-Path $PSScriptRoot 'continuation.log') -RedirectStandardError (Join-Path $PSScriptRoot 'continuation.err') -PassThru -Wait
    Write-Output "Continuation exit code: $($run.ExitCode)"
}
$report = Start-Process -FilePath $python -ArgumentList @('-B','-u','-m','research.igarss_2027.paired_transfer.matrix_report') -WorkingDirectory $root -WindowStyle Hidden -RedirectStandardOutput (Join-Path $PSScriptRoot 'evaluation.log') -RedirectStandardError (Join-Path $PSScriptRoot 'evaluation.err') -PassThru -Wait
exit $report.ExitCode
