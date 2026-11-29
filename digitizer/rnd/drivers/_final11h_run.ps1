# _final11h_run.ps1 — 29.11 §6.386: 135 листов с дочитанными шапками — прод (header_colors_v1.json дополнен) в final_2026-11/FINAL_hdr,
# затем счёт мерой приёмки (score_FINAL_hdr.pkl). Сделанные листы пропускаются. Лог taskS/_final11h.log, маркер "=== FINAL11H DONE ===". UTF-8 С BOM.
$py='D:/ComfyUI/ComfyUI/ComfyUI_windows_portable/python_embeded/python.exe'
$rnd='F:/nds/Auto/digitizer/rnd'
$ts='F:/nds/output/taskS'
$fin='F:/nds/output/final_2026-11'
$log="$ts/_final11h.log"
function Say($m) { "{0}  {1}" -f (Get-Date -Format 'MM-dd HH:mm:ss'), $m | Out-File -FilePath $log -Encoding utf8 -Append }
Say 'старт'
$ps=@()
foreach ($i in 0..3) {
  $a=@('-I','_final_run.py','--out',"$fin/FINAL_hdr",'--sheets',"$ts/header_cloud/sheets_new_1129.txt",'--shard',"$i/4",'--max-hours','5.5')
  $ps += Start-Process -FilePath $py -ArgumentList $a -WorkingDirectory $rnd -WindowStyle Hidden -RedirectStandardOutput "$ts/_final11h_$i.log" -RedirectStandardError "$ts/_final11h_$i.err" -PassThru
  Start-Sleep -Seconds 5
}
foreach ($p in $ps) { $null = $p.Handle; $p.WaitForExit() }
Say ("прогон: {0}" -f ((Get-ChildItem "$ts/_final11h_[0-3].log" | Select-String -Pattern '★' -SimpleMatch) -join ' | '))
$p = Start-Process -FilePath $py -ArgumentList @('-I','_name_cost_prod.py','--dir',$fin,'--mode','FINAL_hdr','--dump',"$fin/score_FINAL_hdr.pkl") -WorkingDirectory $rnd -WindowStyle Hidden -RedirectStandardOutput "$ts/_final11h_score.log" -RedirectStandardError "$ts/_final11h_score.err" -PassThru
$null = $p.Handle; $p.WaitForExit()
Say ("счёт: код {0}; {1}" -f $p.ExitCode, ((Get-Content "$ts/_final11h_score.log" -Encoding utf8 | Select-String -Pattern '★' -SimpleMatch | Select-Object -Last 3) -join ' | '))
Say '=== FINAL11H DONE ==='
