# _trk3_run.ps1 — §6.389: трекер с исправленной архитектурой (--arch 2), данные d120, 12 эпох, сдвиги ±8 px, шаг 4.
# Лог taskS/_trk3.log, маркер "=== TRK3 DONE ===". Идемпотентен (данные — по листам, обучение — по метке). ⚠ UTF-8 С BOM.
$py='D:/ComfyUI/ComfyUI/ComfyUI_windows_portable/python_embeded/python.exe'
$rnd='F:/nds/Auto/digitizer/rnd'
$ts='F:/nds/output/taskS'
$log="$ts/_trk3.log"
function Say($m) { "{0}  {1}" -f (Get-Date -Format 'MM-dd HH:mm:ss'), $m | Out-File -FilePath $log -Encoding utf8 -Append }
function Marker($m) { (Test-Path $log) -and (Select-String -Path $log -Pattern $m -SimpleMatch -Quiet) }
function Run($name, $a) {
  $p = Start-Process -FilePath $py -ArgumentList $a -WorkingDirectory $rnd -WindowStyle Hidden -RedirectStandardOutput "$ts/_trk3_$name.log" -RedirectStandardError "$ts/_trk3_$name.err" -PassThru
  $null = $p.Handle; $p.WaitForExit()
  Say ("{0}: код {1}; {2}" -f $name, $p.ExitCode, ((Get-Content "$ts/_trk3_$name.log" -Encoding utf8 -ErrorAction SilentlyContinue | Select-String -Pattern '★' -SimpleMatch | Select-Object -Last 3) -join ' | '))
  return $p.ExitCode
}
Say 'старт'
if (-not (Marker 'train: код 0')) { $null = Run 'train' @('-I','-X','utf8','_trk.py','train','--arch','2','--epochs','12','--data-dir','d120','--jitter','8','--tag','3') }
if (-not (Marker 'tf: код 0')) { $null = Run 'tf' @('-I','-X','utf8','_trk.py','tf','--arch','2','--tag','3') }
if (-not (Marker 'tf1: код 0')) { $null = Run 'tf1' @('-I','-X','utf8','_trk.py','tf','--arch','1','--tag','2') }
$null = Run 'eval' @('-I','-X','utf8','_trk.py','eval','--arch','2','--tag','3','--step','4')
Say '=== TRK3 DONE ==='
