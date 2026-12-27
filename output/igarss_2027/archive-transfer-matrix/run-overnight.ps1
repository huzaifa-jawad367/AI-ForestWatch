param([Parameter(Mandatory)][string]$StopAtIso)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../../..')).Path
Set-Location -LiteralPath $root
$stop = [DateTimeOffset]::Parse($StopAtIso)
$hours = ($stop - [DateTimeOffset]::Now).TotalHours
$log = Join-Path $PSScriptRoot 'scheduler.log'
if ($hours -le 0) {
    Add-Content -LiteralPath $log 'The scheduled overnight window has ended.'
    exit 0
}
$python = Join-Path $root '.venv/Scripts/python.exe'
$hoursArg = $hours.ToString([System.Globalization.CultureInfo]::InvariantCulture)
@('Started at ' + [DateTimeOffset]::Now.ToString('o')) | Add-Content -LiteralPath $log
$stdout = Join-Path $PSScriptRoot 'training.log'
$stderr = Join-Path $PSScriptRoot 'training.err'
$worker = Start-Process -FilePath $python -ArgumentList @('-B','-u','-m','research.igarss_2027.paired_transfer.archive_matrix','run','--hours',$hoursArg) -WorkingDirectory $root -WindowStyle Hidden -RedirectStandardOutput $stdout -RedirectStandardError $stderr -PassThru -Wait
$result = $worker.ExitCode
Add-Content -LiteralPath $log ("Exited at " + [DateTimeOffset]::Now.ToString('o') + " with code $result")
exit $result

