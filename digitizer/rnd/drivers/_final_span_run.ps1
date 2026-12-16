# _final_span_run.ps1 — §6.407 в проде: пересчёт FINAL на 180 листах срабатывания `line_span_frame` → final_2026-11/FINAL_span
# (4 шарда, готовые пропускаются), счёт score_FINAL_span.pkl. Замена в FINAL — отдельным шагом после сверки. ⚠ UTF-8 С BOM.
$py='D:/ComfyUI/ComfyUI/ComfyUI_windows_portable/python_embeded/python.exe'
$rnd='F:/nds/Auto/digitizer/rnd'
$ts='F:/nds/output/taskS'
$fin='F:/nds/output/final_2026-11'
$log="$ts/_final_span.log"
function Say($m) { "{0}  {1}" -f (Get-Date -Format 'MM-dd HH:mm:ss'), $m | Out-File -FilePath $log -Encoding utf8 -Append }
Say "старт"
$ps=@()
foreach ($i in 0..3) {
  $a=@('-I','_final_run.py','--out',"$fin/FINAL_span",'--sheets',"$ts/final_span_sheets.txt",'--shard',"$i/4",'--max-hours','5.5')
  $ps += Start-Process -FilePath $py -ArgumentList $a -WorkingDirectory $rnd -WindowStyle Hidden -RedirectStandardOutput "$ts/_final_span_$i.log" -RedirectStandardError "$ts/_final_span_$i.err" -PassThru
  Start-Sleep -Seconds 5
}
foreach ($p in $ps) { $null = $p.Handle; $p.WaitForExit() }
Say ("прогон: {0}" -f ((Get-Content "$ts/_final_span_?.log" -Encoding utf8 | Select-String -Pattern '★' -SimpleMatch) -join ' | '))
$p = Start-Process -FilePath $py -ArgumentList @('-I','_name_cost_prod.py','--dir',$fin,'--mode','FINAL_span','--dump',"$fin/score_FINAL_span.pkl") -WorkingDirectory $rnd -WindowStyle Hidden -RedirectStandardOutput "$ts/_final_span_score.log" -RedirectStandardError "$ts/_final_span_score.err" -PassThru
$null = $p.Handle; $p.WaitForExit()
Say ("счёт: код {0}; {1}" -f $p.ExitCode, ((Get-Content "$ts/_final_span_score.log" -Encoding utf8 | Select-String -Pattern '★' -SimpleMatch | Select-Object -Last 3) -join ' | '))
Say "=== FINAL SPAN DONE ==="
