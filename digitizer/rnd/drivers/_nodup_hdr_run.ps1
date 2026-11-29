# _nodup_hdr_run.ps1 — §6.390: без дублей (§6.359) поверх обмена по шапке (NSE28) на 480 листах с цветами шапки.
# Варианты NHS3 (lcnodup=0.3, sum), NHP3 (lcnodup=0.3, p) — параллельно (2 повтора), досчёт до 3 попыток, счёт по режиму,
# _ab_subset NSE28 → вариант. Лог taskS/_noduph.log, маркер "=== NODUPH DONE ===". Идемпотентен (--resume). ⚠ UTF-8 С BOM.
$py='D:/ComfyUI/ComfyUI/ComfyUI_windows_portable/python_embeded/python.exe'
$rnd='F:/nds/Auto/digitizer/rnd'
$ts='F:/nds/output/taskS'
$log="$ts/_noduph.log"
$dt="$ts/nse28"
function Say($m) { "{0}  {1}" -f (Get-Date -Format 'MM-dd HH:mm:ss'), $m | Out-File -FilePath $log -Encoding utf8 -Append }
function Lines($f) { if (Test-Path $f) { @(Get-Content $f -Encoding UTF8 | Where-Object { $_.Trim() }).Count } else { 0 } }
function Run($name, $a) {
  $p = Start-Process -FilePath $py -ArgumentList $a -WorkingDirectory $rnd -WindowStyle Hidden -RedirectStandardOutput "$ts/_noduph_$name.log" -RedirectStandardError "$ts/_noduph_$name.err" -PassThru
  $null = $p.Handle; $p.WaitForExit()
  Say ("{0}: код {1}; {2}" -f $name, $p.ExitCode, ((Get-Content "$ts/_noduph_$name.log" -Encoding utf8 | Select-String -Pattern '★' -SimpleMatch | Select-Object -Last 3) -join ' | '))
  return $p.ExitCode
}
$common="rdpick=3,slotlen=0.18,slotall=1,slotgeom=1,slotfill=1,confveto=0.8,levelink=oof:$ts/level_ink_v7e,levelcut=oof:$ts/cut_cnn_w2,levelshift=1,namestyle=oof:$ts/name_style_v1,linechoice=oof:$ts/line_choice_v19e,lcseg=oof:$ts/ink_seg_f,detour=oof:$ts/detour_seg/oof,detourseg=oof:$ts/ink_seg_f,detourtau=0.75,detourjump=150,hdrswap=$ts/header_cloud/header_colors_pre1129.json"
$xf=@("$ts/tcache_pk3","$ts/tcache_inert|extra","$ts/tcache_seg|alt","$ts/tcache_seg|extra","$ts/tcache_segraw_f|alt","$ts/tcache_segraw_f|extra")
$xo=@("$ts/tcache_out|extra","$ts/tcache_out_inert|extra","$ts/tcache_out_seg|alt","$ts/tcache_out_seg|extra","$ts/tcache_out_segraw|alt","$ts/tcache_out_segraw|extra")
$V = [ordered]@{ 'NHS3' = ',lcnodup=0.3,lcnoduprule=sum'; 'NHP3' = ',lcnodup=0.3' }
Say "старт"
for ($t = 1; $t -le 3; $t++) {
  $procs = @()
  foreach ($m in $V.Keys) {
    $ff = $(if ($t -eq 1) { "$dt/tcache.txt" } else { "$dt/noduph_${m}_f.txt" })
    $fo = $(if ($t -eq 1) { "$dt/outside.txt" } else { "$dt/noduph_${m}_o.txt" })
    $spec = "${m}:$common$($V[$m])"
    # поле, затем вне — одним процессом PowerShell на вариант (последовательно), варианты — параллельно
    $cmd = "& '$py' -I _trace_cache.py replay --sheets '$ff' --cache '$ts/tcache' --extra-cache " + (($xf | % { "'$_'" }) -join ' ') + " --out '$ts/rp_lvl' --conf '$ts/conf_tcache.pkl' --mode '$spec' --resume *> '$ts/_noduph_rp_${m}_f$t.log'; " +
           "& '$py' -I _trace_cache.py replay --sheets '$fo' --cache '$ts/tcache_out' --extra-cache " + (($xo | % { "'$_'" }) -join ' ') + " --out '$ts/rp_lvl' --conf '$ts/conf_tcache.pkl' --mode '$spec' --resume *> '$ts/_noduph_rp_${m}_o$t.log'"
    if ((Lines $ff) + (Lines $fo) -eq 0) { continue }
    $procs += Start-Process -FilePath 'powershell.exe' -ArgumentList @('-NoProfile','-ExecutionPolicy','Bypass','-Command',$cmd) -WorkingDirectory $rnd -WindowStyle Hidden -PassThru
  }
  foreach ($p in $procs) { $null = $p.Handle; $p.WaitForExit() }
  $left = 0
  foreach ($m in $V.Keys) {
    $null = Run "miss_${m}_$t" @('-I','-X','utf8','_replay_missing.py','--mode',$m,'--base','NSE28','--only',"$dt/all.txt",'--out-f',"$dt/noduph_${m}_f.txt",'--out-o',"$dt/noduph_${m}_o.txt")
    $left += (Lines "$dt/noduph_${m}_f.txt") + (Lines "$dt/noduph_${m}_o.txt")
  }
  Say ("попытка {0}: недостаёт {1}" -f $t, $left)
  if ($left -eq 0) { break }
}
foreach ($m in $V.Keys) {
  if (-not (Test-Path "$ts/rp_lvl_$m.pkl")) { $null = Run "score_$m" @('-I','_name_cost_prod.py','--dir',"$ts/rp_lvl",'--mode',$m,'--dump',"$ts/rp_lvl_$m.pkl") }
  if (Test-Path "$ts/rp_lvl_$m.pkl") {
    $null = Run "ab_$m" @('-I','-X','utf8','_ab_subset.py',"$ts/rp_lvl_NS_NSE28.pkl",'NSE28',"$ts/rp_lvl_$m.pkl",$m)
    Get-Content "$ts/_noduph_ab_$m.log" -Encoding utf8 | Where-Object { $_ -match '★' } | ForEach-Object { Say "$m $_" }
  } else { Say "⛔ счёт $m не записан" }
}
Say '=== NODUPH DONE ==='
