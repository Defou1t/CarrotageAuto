# _span_ab_run.ps1 — §6.407: A/B путём отгрузки на 156 листах срабатывания `line_span_frame`: Б (0) и В (0.05), по 2 шарда, затем счёт.
# Лог taskS/_span_ab.log, маркер "=== SPAN AB DONE ===". Перезапуск безопасен (готовые листы пропускаются). ⚠ UTF-8 С BOM.
$py='D:/ComfyUI/ComfyUI/ComfyUI_windows_portable/python_embeded/python.exe'
$rnd='F:/nds/Auto/digitizer/rnd'
$ts='F:/nds/output/taskS'
$out="$ts/span_ab"
$log="$ts/_span_ab.log"
function Say($m) { "{0}  {1}" -f (Get-Date -Format 'MM-dd HH:mm:ss'), $m | Out-File -FilePath $log -Encoding utf8 -Append }
Say "старт"
$ps=@()
foreach ($arm in @(@('B','line_span_frame=0'), @('V','line_span_frame=0.05'))) {
  foreach ($i in 0..1) {
    $a=@('-I','_final_run.py','--out',"$out/$($arm[0])",'--sheets',"$ts/span_ab_sheets.txt",'--shard',"$i/2",'--max-hours','5.5','--no-las','--knob',$arm[1])
    $ps += Start-Process -FilePath $py -ArgumentList $a -WorkingDirectory $rnd -WindowStyle Hidden -RedirectStandardOutput "$ts/_span_ab_$($arm[0])_$i.log" -RedirectStandardError "$ts/_span_ab_$($arm[0])_$i.err" -PassThru
    Start-Sleep -Seconds 5
  }
}
foreach ($p in $ps) { $null = $p.Handle; $p.WaitForExit() }
Say ("прогон: {0}" -f ((Get-Content "$ts/_span_ab_*_?.log" -Encoding utf8 | Select-String -Pattern '★' -SimpleMatch) -join ' | '))
$p = Start-Process -FilePath $py -ArgumentList @('-I','_name_cost_prod.py','--dir',$out,'--mode','B','--mode2','V','--dump',"$ts/span_ab_BV.pkl") -WorkingDirectory $rnd -WindowStyle Hidden -RedirectStandardOutput "$ts/_span_ab_score.log" -RedirectStandardError "$ts/_span_ab_score.err" -PassThru
$null = $p.Handle; $p.WaitForExit()
Say ("счёт: код {0}; {1}" -f $p.ExitCode, ((Get-Content "$ts/_span_ab_score.log" -Encoding utf8 | Select-String -Pattern '★' -SimpleMatch | Select-Object -Last 4) -join ' | '))
Say "=== SPAN AB DONE ==="
