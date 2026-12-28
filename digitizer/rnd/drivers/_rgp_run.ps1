# _rgp_run.ps1 — §6.411–6.412: боевая модель выбора трассы v23p / v24p (--prod-all: поле, вне и сорт A) по данным победившего стенда (версия — первая строка GO_PROD.txt). Маркер "=== RGP DONE ===". UTF-8 с BOM.
$py = 'D:\ComfyUI\ComfyUI\ComfyUI_windows_portable\python_embeded\python.exe'
$rnd = 'F:\nds\Auto\digitizer\rnd'; $ts = 'F:/nds/output/taskS'; $rg = "$ts/rungraph"; $log = "$ts/_rgp.log"
function Say($m) { "{0}  {1}" -f (Get-Date -Format 'MM-dd HH:mm:ss'), $m | Out-File -FilePath $log -Encoding utf8 -Append }
function Has($f, $m) { (Test-Path $f) -and (Select-String -Path $f -Pattern $m -SimpleMatch -Quiet) }
if (Has $log '=== RGP DONE ===') { exit 0 }
Say 'старт'
while (-not (Test-Path "$rg/GO_PROD.txt")) { Start-Sleep -Seconds 15 }   # 27.12, 13:14: ждёт разрешения (GO_PROD.txt); 28.12 память починена — обучение держит 4–5 ГБ
$v = ((Get-Content "$rg/GO_PROD.txt" -TotalCount 1).Trim() -split ' ')[0]; $s = @{ v23f = 'rgm'; v24 = 'rgx' }[$v]; $o = @{ v23f = 'v23p'; v24 = 'v24p' }[$v]; if (-not $s) { Say "СБОЙ: неизвестная версия $v"; exit 1 }; Say "версия $v, данные $s, модель line_choice_$o"
$a = @('-I','-X','utf8','_line_choice_assign.py','--data',"$ts/line_choice_$s",'--data-extra',"$ts/line_choice_out_$s",'--feat','stack','--extra','--bag','10','--vfeat',"$ts/slot_scale.pkl",'--eval-out','--cnn',"$ts/trace_cnn_$s.pkl",'--segf',"$ts/segfeat_$s.pkl",'--joint','--grid','hung:0.05:0.01','--prod-all','--reuse',"$ts/lca_$v.pkl",'--save-dir',"$ts/line_choice_$o",'--dump',"$ts/lca_$o.pkl")
$p = Start-Process -FilePath $py -ArgumentList $a -WorkingDirectory $rnd -WindowStyle Hidden -PassThru -RedirectStandardOutput "$rg/rgp_lca.log" -RedirectStandardError "$rg/rgp_lca.err"
$null = $p.Handle; $p.WaitForExit(); Say ("lca: код {0}; {1}" -f $p.ExitCode, ((Get-Content "$rg/rgp_lca.log" -Encoding utf8 | Where-Object { $_.Trim() } | Select-Object -Last 3) -join ' | '))
if ($p.ExitCode -ne 0) { Say 'СБОЙ'; exit 1 }
Say '=== RGP DONE ==='
