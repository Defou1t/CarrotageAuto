# _rgx_run.ps1 — §6.412: v24 = v23f + обмен хвостами у пар линий (swap 2): пути → кэш → скан → сеть трассы → стенд v24 (после повтора NSE29: память).
# Критерии — ROADMAP §6.412 (до замера). Каждый шаг продолжаем; метка шага — в логе. Маркер "=== RGX DONE ===". UTF-8 с BOM.
$py = 'D:\ComfyUI\ComfyUI\ComfyUI_windows_portable\python_embeded\python.exe'
$rnd = 'F:\nds\Auto\digitizer\rnd'; $ts = 'F:/nds/output/taskS'; $rg = "$ts/rungraph"; $log = "$ts/_rgx.log"
function Say($m) { "{0}  {1}" -f (Get-Date -Format 'MM-dd HH:mm:ss'), $m | Out-File -FilePath $log -Encoding utf8 -Append }
function Has($f, $m) { (Test-Path $f) -and (Select-String -Path $f -Pattern $m -SimpleMatch -Quiet) }
function Go($name, $a) { Start-Process -FilePath $py -ArgumentList (@('-I','-X','utf8') + $a) -WorkingDirectory $rnd -WindowStyle Hidden -PassThru -RedirectStandardOutput "$rg/rgx_$name.log" -RedirectStandardError "$rg/rgx_$name.err" }
function Fin($name, $p) { $null = $p.Handle; $p.WaitForExit(); Say ("{0}: код {1}; {2}" -f $name, $p.ExitCode, ((Get-Content "$rg/rgx_$name.log" -Encoding utf8 -ErrorAction SilentlyContinue | Where-Object { $_.Trim() } | Select-Object -Last 4) -join ' | ')) }
function Step($name, $a) { if (Has $log "[$name] готово") { return }; $p = Go $name $a; Fin $name $p; if ($p.ExitCode -eq 0) { Say "[$name] готово" } else { Say "[$name] СБОЙ"; exit 1 } }
if (Has $log '=== RGX DONE ===') { exit 0 }
Say 'старт'
Step 'solve' @('_rg_all.py','solve','--name','rn34','--out','rn34x','--swap','2','--procs','8')
Step 'cache' @('_rg_cands.py','cache','--name','rn34x','--procs','4')
Step 'scan' @('_rg_cands.py','scan','--name','rn34x','--sfx','rgx','--procs','5')
Step 'cnn' @('_rg_cands.py','cnn','--name','rn34x','--sfx','rgx')
while (-not (Has "$ts/_rgab.log" '[replay_xf] готово') -and -not (Test-Path "$rg/GO_STAND.txt")) { Start-Sleep -Seconds 15 }   # обучение держит до 54 ГБ выделенной памяти — не рядом с повтором
Step 'lca' @('_line_choice_assign.py','--data',"$ts/line_choice_rgx",'--data-extra',"$ts/line_choice_out_rgx",'--feat','stack','--extra','--bag','10','--vfeat',"$ts/slot_scale.pkl",'--eval-out','--cnn',"$ts/trace_cnn_rgx.pkl",'--segf',"$ts/segfeat_rgx.pkl",'--joint','--grid','hung:0.05:0.01','--save-dir',"$ts/line_choice_v24",'--dump',"$ts/lca_v24.pkl")
Get-Content "$rg/rgx_lca.log" -Encoding UTF8 | Select-Object -Last 5 | ForEach-Object { Say $_ }
Say '=== RGX DONE ==='
