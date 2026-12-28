# _rgz_run.ps1 — §6.416: повтор NSE31 = NSE30 + колонки порознь, только затронутые листы (col_f / col_o / col_xo) → счёт → A/B против NSE30 на них же.
# Критерий — ROADMAP §6.416 (до замера). Ждёт конца повтора NSE30 (в _rgy.log «[replay_xf] готово»). Каждый шаг продолжаем. Маркер "=== RGZ DONE ===". UTF-8 с BOM.
$py = 'D:\ComfyUI\ComfyUI\ComfyUI_windows_portable\python_embeded\python.exe'
$rnd = 'F:\nds\Auto\digitizer\rnd'; $ts = 'F:/nds/output/taskS'; $rg = "$ts/rungraph"; $log = "$ts/_rgz.log"; $ylog = "$ts/_rgy.log"
function Say($m) { "{0}  {1}" -f (Get-Date -Format 'MM-dd HH:mm:ss'), $m | Out-File -FilePath $log -Encoding utf8 -Append }
function Has($f, $m) { (Test-Path $f) -and (Select-String -Path $f -Pattern $m -SimpleMatch -Quiet) }
function Go($name, $a) { Start-Process -FilePath $py -ArgumentList (@('-I','-X','utf8') + $a) -WorkingDirectory $rnd -WindowStyle Hidden -PassThru -RedirectStandardOutput "$rg/ab31_$name.log" -RedirectStandardError "$rg/ab31_$name.err" }
function Fin($name, $p) { $null = $p.Handle; $p.WaitForExit(); Say ("{0}: код {1}; {2}" -f $name, $p.ExitCode, ((Get-Content "$rg/ab31_$name.log" -Encoding utf8 -ErrorAction SilentlyContinue | Where-Object { $_.Trim() } | Select-Object -Last 4) -join ' | ')) }
function Step($name, $a) { if (Has $log "[$name] готово") { return }; $p = Go $name $a; Fin $name $p; if ($p.ExitCode -eq 0) { Say "[$name] готово" } else { Say "[$name] СБОЙ"; exit 1 } }
if (Has $log '=== RGZ DONE ===') { exit 0 }
Say 'старт'
while (-not (Has $ylog '[replay_xf] готово')) { Start-Sleep -Seconds 20 }
$ver = 'v24'; $pn = 'rn34y'
$xf = @("$ts/tcache_pk3","$ts/tcache_inert|extra","$ts/tcache_seg|alt","$ts/tcache_seg|extra","$ts/tcache_segraw_f|alt","$ts/tcache_segraw_f|extra","$rg/all/cache/$pn|alt")
$xo = @("$ts/tcache_out|extra","$ts/tcache_out_inert|extra","$ts/tcache_out_seg|alt","$ts/tcache_out_seg|extra","$ts/tcache_out_segraw|alt","$ts/tcache_out_segraw|extra","$rg/all/cache/$pn|alt")
$spec = "NSE31:rdpick=3,slotlen=0.18,slotall=1,slotgeom=1,slotfill=1,confveto=0.8,levelink=oof:$ts/level_ink_v7e,levelcut=oof:$ts/cut_cnn_w2,levelshift=1,namestyle=oof:$ts/name_style_v1,linechoice=oof:$ts/line_choice_$ver,lcseg=oof:$ts/ink_seg_f,detour=oof:$ts/detour_seg/oof,detourseg=oof:$ts/ink_seg_f,detourtau=0.75,detourjump=150,hdrswap=$ts/header_cloud/header_colors.json,lcset=0.15,lcclean=0.05:0.2"
$jt = "$spec,joint=oof:$ts/joint_oof24s,jointseg=oof:$ts/ink_seg_f"   # листы без кэша новых путей: на ходу, веса с колонками
$xon = $xo[0..($xo.Count - 2)]
if (-not (Has $log '[replay] готово')) {
  $ps = @()
  foreach ($r in @(@('f', 'rungraph/col_f.txt', "$ts/tcache", $xf, $spec), @('o', 'rungraph/col_o.txt', "$ts/tcache_out", $xo, $spec), @('xo', 'rungraph/col_xo.txt', "$ts/tcache_out", $xon, $jt))) {
    $nm = "rp_$($r[0])"; $ps += ,@($nm, (Go $nm (@('_trace_cache.py','replay','--sheets',$r[1],'--cache',$r[2],'--extra-cache') + $r[3] + @('--out',"$ts/rp_lvl",'--conf',"$ts/conf_tcache.pkl",'--mode',$r[4],'--shard','0/1','--resume')))); Start-Sleep -Seconds 10
  }
  foreach ($q in $ps) { Fin $q[0] $q[1] }
  Say '[replay] готово'
}
while (-not (Has $ylog '[ab] готово')) { Start-Sleep -Seconds 20 }
Get-Content "$rg/col_f.txt","$rg/col_o.txt","$rg/col_xo.txt" -Encoding utf8 | Where-Object { $_.Trim() } | ForEach-Object -Begin { $l = @() } -Process { $l += $_ } -End { [IO.File]::WriteAllText("$rg/col_all.txt", ($l -join "`n") + "`n", (New-Object Text.UTF8Encoding($false))) }
Step 'score' @('_name_cost_prod.py','--dir',"$ts/rp_lvl",'--mode','NSE31','--dump',"$rg/score_NSE31_0.pkl")
Step 'ab' @('_rg_ab.py','--parts',"$rg/score_NSE31_*.pkl",'--mode','NSE31','--base',"$ts/rp_lvl_NSE30_tf.pkl",'--bkey','NSE30','--out',"$ts/rp_lvl_NSE31_tf.pkl")
Get-Content "$rg/ab31_ab.log" -Encoding UTF8 | ForEach-Object { Say $_ }
Step 'quality' @('_rg_quality.py','--a','NSE30','--b','NSE31','--procs','6')
Get-Content "$rg/ab31_quality.log" -Encoding UTF8 | Select-Object -Last 12 | ForEach-Object { Say $_ }
Step 'strict' @('_strict_stand.py','--workers','5','--mode','NSE31','--tag','rg_NSE31','--sheets',"$rg/col_all.txt")
while (-not (Has $ylog '[strict] готово')) { Start-Sleep -Seconds 20 }
Step 'strictab' @('_strict_ab.py','rg_NSE30','rg_NSE31')
Get-Content "$rg/ab31_strictab.log" -Encoding UTF8 | ForEach-Object { Say $_ }
Say '=== RGZ DONE ==='
