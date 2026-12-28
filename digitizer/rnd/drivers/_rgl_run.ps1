# _rgl_run.ps1 — §6.417: модель уровня масштаба, переученная на новых линиях (выдача NSE30) → стенд v9e против v7e → (по GO_LVLAB) повтор листов с цепочками и A/B.
# Критерий — ROADMAP §6.417 (до замера). Ждёт rungraph/GO_LVL.txt. Каждый шаг продолжаем. Маркер "=== RGL DONE ===". UTF-8 с BOM.
$py = 'D:\ComfyUI\ComfyUI\ComfyUI_windows_portable\python_embeded\python.exe'
$rnd = 'F:\nds\Auto\digitizer\rnd'; $ts = 'F:/nds/output/taskS'; $rg = "$ts/rungraph"; $log = "$ts/_rgl.log"
function Say($m) { "{0}  {1}" -f (Get-Date -Format 'MM-dd HH:mm:ss'), $m | Out-File -FilePath $log -Encoding utf8 -Append }
function Has($f, $m) { (Test-Path $f) -and (Select-String -Path $f -Pattern $m -SimpleMatch -Quiet) }
function Go($name, $a) { Start-Process -FilePath $py -ArgumentList (@('-I','-X','utf8') + $a) -WorkingDirectory $rnd -WindowStyle Hidden -PassThru -RedirectStandardOutput "$rg/lvl_$name.log" -RedirectStandardError "$rg/lvl_$name.err" }
function Fin($name, $p) { $null = $p.Handle; $p.WaitForExit(); Say ("{0}: код {1}; {2}" -f $name, $p.ExitCode, ((Get-Content "$rg/lvl_$name.log" -Encoding utf8 -ErrorAction SilentlyContinue | Where-Object { $_.Trim() } | Select-Object -Last 3) -join ' | ')) }
function Pair($n1, $a1, $n2, $a2) {   # два шага рядом; готовый не повторяем
  $q = @(); foreach ($r in @(@($n1, $a1), @($n2, $a2))) { if (-not (Has $log "[$($r[0])] готово")) { $q += ,@($r[0], (Go $r[0] $r[1])) } }
  foreach ($r in $q) { Fin $r[0] $r[1]; if ($r[1].ExitCode -eq 0) { Say "[$($r[0])] готово" } else { Say "[$($r[0])] СБОЙ"; exit 1 } }
}
function Step($name, $a) { if (Has $log "[$name] готово") { return }; $p = Go $name $a; Fin $name $p; if ($p.ExitCode -eq 0) { Say "[$name] готово" } else { Say "[$name] СБОЙ"; exit 1 } }
if (Has $log '=== RGL DONE ===') { exit 0 }
Say 'старт'
while (-not (Test-Path "$rg/GO_LVL.txt")) { Start-Sleep -Seconds 15 }
$bf = "$ts/level_bench_nse30.pkl"; $bo = "$ts/level_bench_nse30_out.pkl"; $sf = "$ts/level_ink_nse30"; $so = "$ts/level_ink_nse30_out"; $dir = "$ts/rp_lvl/NSE30"
Pair 'build_f' @('_level_bench_build.py','--dir',$dir,'--cache',$bf,'--procs','4') 'build_o' @('_level_bench_build.py','--sheets','outside_sheets.txt','--dir',$dir,'--cache',$bo,'--procs','4')
Pair 'scan_f' @('_level_ink.py','scan','--cache',$bf,'--dir',$dir,'--out',$sf,'--workers','4') 'scan_o' @('_level_ink.py','scan','--cache',$bo,'--dir',$dir,'--out',$so,'--workers','4')
Pair 'channel_f' @('_cut_channel.py','--scans',$sf,'--model',"$ts/cut_cnn_w2",'--inn','96','--outw','64','--out',"$ts/cut_channel_nse30_f.pkl") 'channel_o' @('_cut_channel.py','--scans',$so,'--model',"$ts/cut_cnn_w2",'--inn','96','--outw','64','--out',"$ts/cut_channel_nse30_o.pkl")
Step 'merge' @('_merge_pkl.py',"$ts/cut_channel_nse30.pkl","$ts/cut_channel_nse30_f.pkl","$ts/cut_channel_nse30_o.pkl")
Step 'train' @('_level_ink.py','train','--cache',$bf,'--out',$sf,'--data-extra',$so,'--cache-extra',$bo,'--eval-out','--steps','4000','--seeds','3','--cutch',"$ts/cut_channel_nse30.pkl",'--save-dir',"$ts/level_ink_v9e",'--dump',"$ts/level_ink_pred_v9e.pkl",'--model-out',"$ts/level_ink_v9e_model.pt")
Get-Content "$rg/lvl_train.log" -Encoding UTF8 | Select-String -Pattern '★|верных уровней' | ForEach-Object { Say $_.Line }
Say '=== RGL DONE ==='
