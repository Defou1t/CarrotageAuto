# _rgy_run.ps1 — §6.412 критерий (в): повтор прода NSE30 (v24: обмен хвостами) → счёт → A/B против NSE28; к NSE29 — на листах, где он досчитан.

# Критерии — ROADMAP §6.412 (до замера); с 28.12 вместе с правилом чистоты §6.415 (lcclean). Ждёт rungraph/GO_AB24.txt. Каждый шаг продолжаем. Маркер "=== RGY DONE ===". UTF-8 с BOM.

$py = 'D:\ComfyUI\ComfyUI\ComfyUI_windows_portable\python_embeded\python.exe'

$rnd = 'F:\nds\Auto\digitizer\rnd'; $ts = 'F:/nds/output/taskS'; $rg = "$ts/rungraph"; $log = "$ts/_rgy.log"

function Say($m) { "{0}  {1}" -f (Get-Date -Format 'MM-dd HH:mm:ss'), $m | Out-File -FilePath $log -Encoding utf8 -Append }

function Has($f, $m) { (Test-Path $f) -and (Select-String -Path $f -Pattern $m -SimpleMatch -Quiet) }

function Go($name, $a) { Start-Process -FilePath $py -ArgumentList (@('-I','-X','utf8') + $a) -WorkingDirectory $rnd -WindowStyle Hidden -PassThru -RedirectStandardOutput "$rg/ab30_$name.log" -RedirectStandardError "$rg/ab30_$name.err" }

function Fin($name, $p) { $null = $p.Handle; $p.WaitForExit(); Say ("{0}: код {1}; {2}" -f $name, $p.ExitCode, ((Get-Content "$rg/ab30_$name.log" -Encoding utf8 -ErrorAction SilentlyContinue | Where-Object { $_.Trim() } | Select-Object -Last 4) -join ' | ')) }

function Step($name, $a) { if (Has $log "[$name] готово") { return }; $p = Go $name $a; Fin $name $p; if ($p.ExitCode -eq 0) { Say "[$name] готово" } else { Say "[$name] СБОЙ"; exit 1 } }

if (Has $log '=== RGY DONE ===') { exit 0 }

Say 'старт'

while (-not (Test-Path "$rg/GO_AB24.txt")) { Start-Sleep -Seconds 10 }

$ver = 'v24'; $pn = 'rn34x'

Copy-Item "$ts/line_choice_v19e/trace_cnn_*.pt" "$ts/line_choice_$ver/" -Force   # сети трассы — те же, что у v19e

$xf = @("$ts/tcache_pk3","$ts/tcache_inert|extra","$ts/tcache_seg|alt","$ts/tcache_seg|extra","$ts/tcache_segraw_f|alt","$ts/tcache_segraw_f|extra","$rg/all/cache/$pn|alt")

$xo = @("$ts/tcache_out|extra","$ts/tcache_out_inert|extra","$ts/tcache_out_seg|alt","$ts/tcache_out_seg|extra","$ts/tcache_out_segraw|alt","$ts/tcache_out_segraw|extra","$rg/all/cache/$pn|alt")

$spec = "NSE30:rdpick=3,slotlen=0.18,slotall=1,slotgeom=1,slotfill=1,confveto=0.8,levelink=oof:$ts/level_ink_v7e,levelcut=oof:$ts/cut_cnn_w2,levelshift=1,namestyle=oof:$ts/name_style_v1,linechoice=oof:$ts/line_choice_$ver,lcseg=oof:$ts/ink_seg_f,detour=oof:$ts/detour_seg/oof,detourseg=oof:$ts/ink_seg_f,detourtau=0.75,detourjump=150,hdrswap=$ts/header_cloud/header_colors.json,lcset=0.15,lcclean=0.05:0.2"

$jt = "$spec,joint=oof:$ts/joint_oof24,jointseg=oof:$ts/ink_seg_f"   # листы без кэша новых путей: совместное ведение на ходу, веса вне фолда скважины

$xfn = $xf[0..($xf.Count - 2)]; $xon = $xo[0..($xo.Count - 2)]

foreach ($r in @(@('f', 'rungraph/ab_f.txt', "$ts/tcache", $xf, $spec), @('o', 'rungraph/ab_o.txt', "$ts/tcache_out", $xo, $spec), @('xo', 'rungraph/ab_xo.txt', "$ts/tcache_out", $xon, $jt), @('xf', 'rungraph/ab_xf.txt', "$ts/tcache", $xfn, $jt))) {

  if (Has $log "[replay_$($r[0])] готово") { continue }

  $ps = @(); foreach ($i in 0..2) { if ($i -eq 2) { while (-not (Test-Path "$rg/GO_3.txt")) { Start-Sleep -Seconds 10 } }; $nm = "rp_$($r[0])$i"; $ps += ,@($nm, (Go $nm (@('_trace_cache.py','replay','--sheets',$r[1],'--cache',$r[2],'--extra-cache') + $r[3] + @('--out',"$ts/rp_lvl",'--conf',"$ts/conf_tcache.pkl",'--mode',$r[4],'--shard',"$i/3",'--resume')))); Start-Sleep -Seconds 15 }

  foreach ($q in $ps) { Fin $q[0] $q[1] }

  Say "[replay_$($r[0])] готово"

}

Step 'missing' @('_replay_missing.py','--mode','NSE30','--base','NSE28','--out-f',"$rg/miss_f.txt",'--out-o',"$rg/miss_o.txt")

if (-not (Has $log '[score] готово')) {

  $ps = @(); foreach ($i in 0..7) { $ps += ,@("score_$i", (Go "score_$i" @('_name_cost_prod.py','--dir',"$ts/rp_lvl",'--mode','NSE30','--shard',"$i/8",'--dump',"$rg/score_NSE30_$i.pkl"))) }

  foreach ($q in $ps) { Fin $q[0] $q[1] }

  Say '[score] готово'

}

Step 'ab' @('_rg_ab.py','--parts',"$rg/score_NSE30_*.pkl",'--mode','NSE30','--out',"$ts/rp_lvl_NSE30_tf.pkl")

Get-Content "$rg/ab30_ab.log" -Encoding UTF8 | ForEach-Object { Say $_ }

Step 'quality' @('_rg_quality.py','--a','NSE28','--b','NSE30','--procs','8')

if (-not (Has $log '[strict] готово')) {

  $ps = @(); foreach ($m in 'NSE28','NSE30') { $ps += ,@("strict_$m", (Go "strict_$m" @('_strict_stand.py','--workers','5','--mode',$m,'--tag',"rg_$m"))) }

  foreach ($q in $ps) { Fin $q[0] $q[1] }

  Say '[strict] готово'

}

Step 'strictab' @('_strict_ab.py','rg_NSE28','rg_NSE30')

Get-Content "$rg/ab30_strictab.log" -Encoding UTF8 | ForEach-Object { Say $_ }

Say '=== RGY DONE ==='

