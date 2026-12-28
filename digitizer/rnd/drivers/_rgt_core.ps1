# _rgt_core.ps1 — §6.419: ХВОСТОВОЙ ПОВТОР: линии готового режима ($lines) → правки после выбора трассы ($add) и уровни ($level) → счёт → A/B против $base.
# Подключается точкой из обёртки, где заданы $tag, $mode, $base, $basePkl, $go, $lines, $add, $level, $joint (совместное ведение на ходу — для листов без кэша путей).
# Проба 28.12: без правок выдача побайтно равна готовому режиму (10 из 10 листов), ~1 с на лист. Каждый шаг продолжаем. UTF-8 с BOM.
$py = 'D:\ComfyUI\ComfyUI\ComfyUI_windows_portable\python_embeded\python.exe'
$rnd = 'F:\nds\Auto\digitizer\rnd'; $rg = "$ts/rungraph"; $log = "$ts/_rg$tag.log"
function Say($m) { "{0}  {1}" -f (Get-Date -Format 'MM-dd HH:mm:ss'), $m | Out-File -FilePath $log -Encoding utf8 -Append }
function Has($f, $m) { (Test-Path $f) -and (Select-String -Path $f -Pattern $m -SimpleMatch -Quiet) }
function Go($name, $a) { Start-Process -FilePath $py -ArgumentList (@('-I','-X','utf8') + $a) -WorkingDirectory $rnd -WindowStyle Hidden -PassThru -RedirectStandardOutput "$rg/${mode}_$name.log" -RedirectStandardError "$rg/${mode}_$name.err" }
function Fin($name, $p) { $null = $p.Handle; $p.WaitForExit(); Say ("{0}: код {1}; {2}" -f $name, $p.ExitCode, ((Get-Content "$rg/${mode}_$name.log" -Encoding utf8 -ErrorAction SilentlyContinue | Where-Object { $_.Trim() } | Select-Object -Last 4) -join ' | ')) }
function Step($name, $a) { if (Has $log "[$name] готово") { return }; $p = Go $name $a; Fin $name $p; if ($p.ExitCode -eq 0) { Say "[$name] готово" } else { Say "[$name] СБОЙ"; exit 1 } }
$done = "=== RG$($tag.ToUpper()) DONE ==="
if (Has $log $done) { exit 0 }
Say 'старт'
while (-not (Test-Path "$rg/$go")) { Start-Sleep -Seconds 10 }
$xf = @("$ts/tcache_pk3","$ts/tcache_inert|extra","$ts/tcache_seg|alt","$ts/tcache_seg|extra","$ts/tcache_segraw_f|alt","$ts/tcache_segraw_f|extra")
$xo = @("$ts/tcache_out|extra","$ts/tcache_out_inert|extra","$ts/tcache_out_seg|alt","$ts/tcache_out_seg|extra","$ts/tcache_out_segraw|alt","$ts/tcache_out_segraw|extra")
$new = "$rg/all/cache/$pn|alt"
$spec = "${mode}:rdpick=3,slotlen=0.18,slotall=1,slotgeom=1,slotfill=1,confveto=0.8,$level,levelcut=oof:$ts/cut_cnn_w2,levelshift=1,linechoice=x,linesfrom=$lines$add"
$jt = "$spec,joint=$joint,jointseg=oof:$ts/ink_seg_f"
foreach ($r in @(@('f', 'rungraph/ab_f.txt', "$ts/tcache", ($xf + $new), $spec), @('o', 'rungraph/ab_o.txt', "$ts/tcache_out", ($xo + $new), $spec), @('xo', 'rungraph/ab_xo.txt', "$ts/tcache_out", $xo, $jt), @('xf', 'rungraph/ab_xf.txt', "$ts/tcache", $xf, $jt))) {
  if (Has $log "[replay_$($r[0])] готово") { continue }
  $ps = @(); foreach ($i in 0..2) { $nm = "rp_$($r[0])$i"; $ps += ,@($nm, (Go $nm (@('_trace_cache.py','replay','--sheets',$r[1],'--cache',$r[2],'--extra-cache') + $r[3] + @('--out',"$ts/rp_lvl",'--conf',"$ts/conf_tcache.pkl",'--mode',$r[4],'--shard',"$i/3",'--resume')))); Start-Sleep -Seconds 10 }
  $bad = 0; foreach ($q in $ps) { Fin $q[0] $q[1]; if ($q[1].ExitCode -ne 0) { $bad++ } }
  if ($bad) { Say "[replay_$($r[0])] СБОЙ"; exit 1 }
  Say "[replay_$($r[0])] готово"
}
if (-not (Has $log '[score] готово')) {
  $ps = @(); foreach ($i in 0..7) { $ps += ,@("score_$i", (Go "score_$i" @('_name_cost_prod.py','--dir',"$ts/rp_lvl",'--mode',$mode,'--shard',"$i/8",'--dump',"$rg/score_${mode}_$i.pkl"))) }
  foreach ($q in $ps) { Fin $q[0] $q[1] }
  Say '[score] готово'
}
Step 'ab' @('_rg_ab.py','--parts',"$rg/score_${mode}_*.pkl",'--mode',$mode,'--base',$basePkl,'--bkey',$base,'--out',"$ts/rp_lvl_${mode}_tf.pkl")
Get-Content "$rg/${mode}_ab.log" -Encoding UTF8 | ForEach-Object { Say $_ }
Step 'quality' @('_rg_quality.py','--a',$base,'--b',$mode,'--procs','8')
Get-Content "$rg/${mode}_quality.log" -Encoding UTF8 | Select-Object -Last 14 | ForEach-Object { Say $_ }
Step 'strict' @('_strict_stand.py','--workers','6','--mode',$mode,'--tag',"rg_$mode")
Step 'strictab' @('_strict_ab.py',"rg_$base","rg_$mode")
Get-Content "$rg/${mode}_strictab.log" -Encoding UTF8 | ForEach-Object { Say $_ }
Say $done
