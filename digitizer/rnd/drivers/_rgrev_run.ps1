# _rgrev_run.ps1 — §6.411: 40 листов проверки заказчика новой версией (полный путь прода, модели фолда скважины листа) → страница. Ждёт конца повтора (видеокарта).
# Маркер "=== RGREV DONE ===". UTF-8 с BOM.
$py = 'D:\ComfyUI\ComfyUI\ComfyUI_windows_portable\python_embeded\python.exe'
$rnd = 'F:\nds\Auto\digitizer\rnd'; $ts = 'F:/nds/output/taskS'; $rg = "$ts/rungraph"; $log = "$ts/_rgrev.log"; $out = 'F:/nds/output/final_2026-12/REVIEW_oof'
function Say($m) { "{0}  {1}" -f (Get-Date -Format 'MM-dd HH:mm:ss'), $m | Out-File -FilePath $log -Encoding utf8 -Append }
function Has($f, $m) { (Test-Path $f) -and (Select-String -Path $f -Pattern $m -SimpleMatch -Quiet) }
if (Has $log '=== RGREV DONE ===') { exit 0 }
Say 'старт'
while (-not (Test-Path "$rg/REV.txt")) { Start-Sleep -Seconds 15 }   # REV.txt: «версия каталог_сетей_ведения», напр. «v24 joint_oof24» — кладётся, когда версия выбрана
$ver, $jo = (Get-Content "$rg/REV.txt" -TotalCount 1).Trim().Split(' ')
$kn = @("level_ink=oof:$ts/level_ink_v7e","level_cut=oof:$ts/cut_cnn_w2","name_style=oof:$ts/name_style_v1","line_choice=oof:$ts/line_choice_$ver","line_choice_seg=oof:$ts/ink_seg_f","detour=oof:$ts/detour_seg/oof","detour_seg=oof:$ts/ink_seg_f","joint_trace=oof:$ts/$jo","joint_seg=oof:$ts/ink_seg_f","lc_joint_set=0.15","rowdec_ink_seg=oof:$ts/ink_seg_f:0.05,-1")
$k = @(); foreach ($q in $kn) { $k += @('--knob', $q) }
$ps = @()
foreach ($i in 0..2) { $ps += ,(Start-Process -FilePath $py -ArgumentList (@('-I','-X','utf8','_final_run.py','--out',$out,'--sheets',"$rg/rev40.txt",'--no-las','--shard',"$i/3") + $k) -WorkingDirectory $rnd -WindowStyle Hidden -PassThru -RedirectStandardOutput "$rg/rev_$i.log" -RedirectStandardError "$rg/rev_$i.err"); Start-Sleep -Seconds 10 }
foreach ($i in 0..2) { $null = $ps[$i].Handle; $ps[$i].WaitForExit(); Say ("шард {0}: код {1}; {2}" -f $i, $ps[$i].ExitCode, ((Get-Content "$rg/rev_$i.log" -Encoding utf8 | Where-Object { $_.Trim() } | Select-Object -Last 1) -join ' | ')) }
$p = Start-Process -FilePath $py -ArgumentList @('-I','-X','utf8','_review_page.py','--src',$out,'--old','F:/nds/output/final_2026-11/FINAL','--out','F:/nds/output/review_2026-12-27_new') -WorkingDirectory $rnd -WindowStyle Hidden -PassThru -RedirectStandardOutput "$rg/rev_page.log" -RedirectStandardError "$rg/rev_page.err"
$null = $p.Handle; $p.WaitForExit(); Say ("страница: код {0}; {1}" -f $p.ExitCode, ((Get-Content "$rg/rev_page.log" -Encoding utf8 | Where-Object { $_.Trim() } | Select-Object -Last 1) -join ' | '))
if ($p.ExitCode -ne 0) { Say 'СБОЙ'; exit 1 }
Say '=== RGREV DONE ==='
