# _rgab_run.ps1 — §6.411 шаг 6: модели связи и опознания → K путей всех листов → кандидаты выбора трассы → стенд v23e → повтор NSE29 → счёт → A/B.
# Критерии — ROADMAP §6.411 (до замера). Каждый шаг продолжаем; метка шага — в логе. Маркер "=== RGAB DONE ===". UTF-8 с BOM.
$py = 'D:\ComfyUI\ComfyUI\ComfyUI_windows_portable\python_embeded\python.exe'
$rnd = 'F:\nds\Auto\digitizer\rnd'; $ts = 'F:/nds/output/taskS'; $rg = "$ts/rungraph"; $log = "$ts/_rgab.log"
function Say($m) { "{0}  {1}" -f (Get-Date -Format 'MM-dd HH:mm:ss'), $m | Out-File -FilePath $log -Encoding utf8 -Append }
function Has($f, $m) { (Test-Path $f) -and (Select-String -Path $f -Pattern $m -SimpleMatch -Quiet) }
function Go($name, $a) { Start-Process -FilePath $py -ArgumentList (@('-I','-X','utf8') + $a) -WorkingDirectory $rnd -WindowStyle Hidden -PassThru -RedirectStandardOutput "$rg/ab_$name.log" -RedirectStandardError "$rg/ab_$name.err" }
function Fin($name, $p) { $null = $p.Handle; $p.WaitForExit(); Say ("{0}: код {1}; {2}" -f $name, $p.ExitCode, ((Get-Content "$rg/ab_$name.log" -Encoding utf8 -ErrorAction SilentlyContinue | Where-Object { $_.Trim() } | Select-Object -Last 4) -join ' | ')) }
function Step($name, $a) { if (Has $log "[$name] готово") { return }; $p = Go $name $a; Fin $name $p; if ($p.ExitCode -eq 0) { Say "[$name] готово" } else { Say "[$name] СБОЙ"; exit 1 } }
if (Has $log '=== RGAB DONE ===') { exit 0 }
Say 'старт'
while (-not (Has "$ts/_rgchain.log" '=== RGCHAIN DONE ===')) { Start-Sleep -Seconds 15 }
while (-not (Test-Path "$rg/GO_MODELS.txt")) { Start-Sleep -Seconds 10 }   # 27.12: связи внахлёст — ждём пересчёта feats
$net = (Get-Content "$rg/emb/GO.txt" -TotalCount 1).Trim().Split(' ')[0]
Step 'models' @('_rg_all.py','models','--name',$net,'--procs','6')
Step 'solve' @('_rg_all.py','solve','--name',$net,'--procs','9')
Step 'cache' @('_rg_cands.py','cache','--name',$net,'--procs','4')
Step 'scan' @('_rg_cands.py','scan','--name',$net,'--sfx','rg','--procs','6')
Step 'cnn' @('_rg_cands.py','cnn','--name',$net,'--sfx','rg')
Step 'lca' @('_line_choice_assign.py','--data',"$ts/line_choice_rg",'--data-extra',"$ts/line_choice_out_rg",'--feat','stack','--extra','--bag','10','--vfeat',"$ts/slot_scale.pkl",'--eval-out','--cnn',"$ts/trace_cnn_rg.pkl",'--segf',"$ts/segfeat_rg.pkl",'--joint','--grid','hung:0.05:0.01','--save-dir',"$ts/line_choice_v23e",'--dump',"$ts/lca_v23e.pkl")
while (-not (Test-Path "$rg/VER.txt")) { Start-Sleep -Seconds 10 }   # 27.12: что идёт в повтор — «v23f rn34m rgm_lca.log» или «v23e rn34 ab_lca.log»
$ver, $pn, $lf = (Get-Content "$rg/VER.txt" -TotalCount 1).Trim().Split(' ')
$L = Get-Content "$rg/$lf" -Encoding UTF8
$fo = $L | Where-Object { $_ -match 'hung:0\.05:0\.01\s+поле\+вне' } | Select-Object -Last 1; $sa = $L | Where-Object { $_ -match 'hung:0\.05:0\.01\s+сорт A' } | Select-Object -Last 1
$dfo = if ($fo -match 'Δ ([+-]?\d+)') { [int]$Matches[1] } else { -99999 }; $dsa = if ($sa -match 'Δ ([+-]?\d+)') { [int]$Matches[1] } else { -99999 }
Say ("в повтор {2}: поле+вне Δ {0} (нужно >= 1566), сорт A Δ {1} (нужно >= 202)" -f $dfo, $dsa, $ver)
if ($dfo -lt 1566 -or $dsa -lt 202) { Say 'стенд не прошёл — повтор NSE29 не запускаю'; Say '=== RGAB DONE ==='; exit 0 }
Copy-Item "$ts/line_choice_v19e/trace_cnn_*.pt" "$ts/line_choice_$ver/" -Force   # сети трассы — те же, что у v19e
while (-not (Test-Path "$rg/GO_REPLAY.txt")) { Start-Sleep -Seconds 10 }
$xf = @("$ts/tcache_pk3","$ts/tcache_inert|extra","$ts/tcache_seg|alt","$ts/tcache_seg|extra","$ts/tcache_segraw_f|alt","$ts/tcache_segraw_f|extra","$rg/all/cache/$pn|alt")
$xo = @("$ts/tcache_out|extra","$ts/tcache_out_inert|extra","$ts/tcache_out_seg|alt","$ts/tcache_out_seg|extra","$ts/tcache_out_segraw|alt","$ts/tcache_out_segraw|extra","$rg/all/cache/$pn|alt")
$spec = "NSE29:rdpick=3,slotlen=0.18,slotall=1,slotgeom=1,slotfill=1,confveto=0.8,levelink=oof:$ts/level_ink_v7e,levelcut=oof:$ts/cut_cnn_w2,levelshift=1,namestyle=oof:$ts/name_style_v1,linechoice=oof:$ts/line_choice_$ver,lcseg=oof:$ts/ink_seg_f,detour=oof:$ts/detour_seg/oof,detourseg=oof:$ts/ink_seg_f,detourtau=0.75,detourjump=150,hdrswap=$ts/header_cloud/header_colors.json,lcset=0.15"
$jt = "$spec,joint=oof:$ts/joint_oof,jointseg=oof:$ts/ink_seg_f"   # листы без кэша новых путей: совместное ведение на ходу, веса вне фолда скважины
$xfn = $xf[0..($xf.Count - 2)]; $xon = $xo[0..($xo.Count - 2)]
foreach ($r in @(@('f', 'rungraph/ab_f.txt', "$ts/tcache", $xf, $spec), @('o', 'rungraph/ab_o.txt', "$ts/tcache_out", $xo, $spec), @('xo', 'rungraph/ab_xo.txt', "$ts/tcache_out", $xon, $jt), @('xf', 'rungraph/ab_xf.txt', "$ts/tcache", $xfn, $jt))) {
  if (Has $log "[replay_$($r[0])] готово") { continue }
  while (Test-Path "$rg/HOLD_AB.txt") { Start-Sleep -Seconds 15 }   # 27.12, 14:10: пауза после группы поля — машина нужнее версии v24 (§6.412)
  $ps = @(); foreach ($i in 0..2) { $nm = "rp_$($r[0])$i"; $ps += ,@($nm, (Go $nm (@('_trace_cache.py','replay','--sheets',$r[1],'--cache',$r[2],'--extra-cache') + $r[3] + @('--out',"$ts/rp_lvl",'--conf',"$ts/conf_tcache.pkl",'--mode',$r[4],'--shard',"$i/3",'--resume')))); Start-Sleep -Seconds 15 }
  foreach ($q in $ps) { Fin $q[0] $q[1] }
  Say "[replay_$($r[0])] готово"
}
Step 'missing' @('_replay_missing.py','--mode','NSE29','--base','NSE28','--out-f',"$rg/miss_f.txt",'--out-o',"$rg/miss_o.txt")
if (-not (Has $log '[score] готово')) {
  $ps = @(); foreach ($i in 0..7) { $ps += ,@("score_$i", (Go "score_$i" @('_name_cost_prod.py','--dir',"$ts/rp_lvl",'--mode','NSE29','--shard',"$i/8",'--dump',"$rg/score_NSE29_$i.pkl"))) }
  foreach ($q in $ps) { Fin $q[0] $q[1] }
  Say '[score] готово'
}
Step 'ab' @('_rg_ab.py','--parts',"$rg/score_NSE29_*.pkl",'--mode','NSE29','--out',"$ts/rp_lvl_NSE29_tf.pkl")
Get-Content "$rg/ab_ab.log" -Encoding UTF8 | ForEach-Object { Say $_ }
Step 'quality' @('_rg_quality.py','--a','NSE28','--b','NSE29','--procs','8')
if (-not (Has $log '[strict] готово')) {
  $ps = @(); foreach ($m in 'NSE28','NSE29') { $ps += ,@("strict_$m", (Go "strict_$m" @('_strict_stand.py','--workers','5','--mode',$m,'--tag',"rg_$m"))) }
  foreach ($q in $ps) { Fin $q[0] $q[1] }
  Say '[strict] готово'
}
Step 'strictab' @('_strict_ab.py','rg_NSE28','rg_NSE29')
Get-Content "$rg/ab_strictab.log" -Encoding UTF8 | ForEach-Object { Say $_ }
Say '=== RGAB DONE ==='
