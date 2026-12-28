# nds_keepalive.ps1 — сторож драйверов (20.09, правило заказчика «чтобы время не терялось»).
# Раз в 10 минут (задача nds_keepalive): для каждого драйвера — если в его логе нет маркера конца и задача
# планировщика не Running, запустить задачу заново. Драйверы идемпотентны (супервизор, .part.pkl, снимки),
# чужие живые шарды они подхватывают, а не дублируют. ⚠ UTF-8 С BOM; маркеры — ASCII.
$log = 'F:\nds\output\taskS\_keepalive.log'
function Say($m) { "{0}  {1}" -f (Get-Date -Format 'MM-dd HH:mm:ss'), $m | Out-File -FilePath $log -Encoding utf8 -Append }
# ★ 26.09: отработавшие задачи сняты с планировщика (аудит проекта); в списке — только живые драйверы.
$jobs = @(
  @{ task='nds_seqbig';     log='F:\nds\output\taskS\_seqbig.log';    done='=== SEQBIG DONE ===' },
  @{ task='nds_sweep';      log='F:\nds\output\taskS\_sweep.log';     done='=== SWEEP DONE ===' },
  @{ task='nds_seqwide';    log='F:\nds\output\taskS\_seqwide.log';   done='=== SEQWIDE DONE ===' },
  @{ task='nds_seqhist';    log='F:\nds\output\taskS\_seqhist.log';   done='=== SEQHIST DONE ===' },
  @{ task='nds_knobab_hold'; log='F:\nds\output\taskS\_knobab_hold.log'; done='=== KNOBAB DONE ===' },
  @{ task='nds_gapfill';    log='F:\nds\output\taskS\_gapfill.log';   done='=== GAPFILL DONE ===' },
  @{ task='nds_holdfill';   log='F:\nds\output\taskS\_holdfill.log';  done='=== HOLDFILL DONE ===' },
  @{ task='nds_conf';       log='F:\nds\output\taskS\_conf.log';      done='=== CONF DONE ===' },
  @{ task='nds_veto';       log='F:\nds\output\taskS\_veto.log';      done='=== VETO DONE ===' },
  @{ task='nds_take';       log='F:\nds\output\taskS\_take.log';      done='=== TAKE DONE ===' },
  @{ task='nds_holdveto';   log='F:\nds\output\taskS\_holdveto.log';  done='=== HOLDVETO DONE ===' },
  @{ task='nds_knobab_embx'; log='F:\nds\output\taskS\_knobab_embx.log'; done='=== KNOBAB DONE ===' },
  @{ task='nds_upgrade';    log='F:\nds\output\taskS\_upgrade.log';   done='=== UPGRADE DONE ===' },
  @{ task='nds_rowdec_all'; log='F:\nds\output\taskS\_rowdec_all.log'; done='=== ROWDEC_ALL DONE ===' },
  @{ task='nds_rowdec_train'; log='F:\nds\output\taskS\_rowdec_train_f3.log'; done='=== TRAIN DONE ===' },
  @{ task='nds_rowdec_screen'; log='F:\nds\output\taskS\_rowdec_screen.log'; done='=== SCREEN DONE ===' },
  @{ task='nds_rowdec_rest'; log='F:\nds\output\taskS\_rowdec_rest.log'; done='=== REST DONE ===' },
  @{ task='nds_allk_crops'; log='F:\nds\output\taskS\_allk_crops.log'; done='=== ALLK CROPS DONE ===' },
  @{ task='nds_pool_allk'; log='F:\nds\output\taskS\pool\allk\pool.log'; done='=== POOL DONE ===' },
  @{ task='nds_allk_chain'; log='F:\nds\output\taskS\_allk_chain.log'; done='=== CHAIN DONE ===' },
  @{ task='nds_ens_screen'; log='F:\nds\output\taskS\_ens_screen.log'; done='=== ENS SCREEN DONE ===' },
  @{ task='nds_pool_ensk'; log='F:\nds\output\taskS\pool\ensk\pool.log'; done='=== POOL DONE ===' },
  @{ task='nds_ens_screen2'; log='F:\nds\output\taskS\_ens_screen2.log'; done='=== ENS SCREEN DONE ===' },
  @{ task='nds_ens_chain'; log='F:\nds\output\taskS\_ens_chain.log'; done='=== ENS CHAIN DONE ===' },
  @{ task='nds_pool_cap'; log='F:\nds\output\taskS\pool\cap\pool.log'; done='=== POOL DONE ===' },
  @{ task='nds_cap64_chain'; log='F:\nds\output\taskS\_cap64_chain.log'; done='=== CHAIN DONE ===' },
  @{ task='nds_cap96_chain'; log='F:\nds\output\taskS\_cap96_chain.log'; done='=== CHAIN DONE ===' },
  @{ task='nds_tile_chain'; log='F:\nds\output\taskS\_tile_chain.log'; done='=== CHAIN DONE ===' },
  @{ task='nds_t256_chain'; log='F:\nds\output\taskS\_t256_chain.log'; done='=== CHAIN DONE ===' },
  @{ task='nds_allk512_crops'; log='F:\nds\output\taskS\_allk512_crops.log'; done='=== ALLK512 CROPS DONE ===' },
  @{ task='nds_ctx_chain'; log='F:\nds\output\taskS\_ctx_chain.log'; done='=== CHAIN DONE ===' },
  @{ task='nds_snap_field'; log='F:\nds\output\taskS\_snap_field.log'; done='=== SNAP DONE ===' },
  # 02.11: после отключения питания 01.11 (ПК стоял ~37 ч) — итоговая оцифровка и цепочки §6.350–6.352 (все перезапускаемы)
  @{ task='nds_final';        log='F:\nds\output\taskS\_final.log';        done='=== FINAL DONE ===' },
  @{ task='nds_final_exif';   log='F:\nds\output\taskS\_final_exif.log';   done='=== FINAL EXIF DONE ===' },
  @{ task='nds_segfam';       log='F:\nds\output\taskS\_segfam.log';       done='=== SEGFAM DONE ===' },
  @{ task='nds_segfampaths';  log='F:\nds\output\taskS\_segfampaths.log';  done='=== SEGFAM PATHS DONE ===' },
  @{ task='nds_segfamfull';   log='F:\nds\output\taskS\_segfamfull.log';   done='=== SEGFAM FULL DONE ===' },
  @{ task='nds_compact_quar'; log='F:\nds\output\taskS\_compact.log';      done='=== COMPACT QUAR DONE ===' },
  @{ task='nds_segclean';     log='F:\nds\output\taskS\_segclean.log';     done='=== SEGCLEAN DONE ===' },
  @{ task='nds_tm80';         log='F:\nds\output\taskS\_tm80.log';         done='=== TM80 DONE ===' },
  @{ task='nds_detour_ab';    log='F:\nds\output\taskS\_detour_ab.log';    done='=== DETOUR AB DONE ===' },
  @{ task='nds_spikeseg';     log='F:\nds\output\taskS\_spikeseg.log';     done='=== SPIKESEG DONE ===' },
  @{ task='nds_spike_ab';     log='F:\nds\output\taskS\_spike_ab.log';     done='=== SPIKE AB DONE ===' },
  @{ task='nds_nse22_fix';    log='F:\nds\output\taskS\_nse22_fix.log';    done='=== NSE22 FIX DONE ===' },
  @{ task='nds_segvote_ab';   log='F:\nds\output\taskS\_segvote_ab.log';   done='=== SEGVOTE AB DONE ===' },
  @{ task='nds_nodup';        log='F:\nds\output\taskS\_nodup.log';        done='=== NODUP DONE ===' },
  @{ task='nds_nodupn';       log='F:\nds\output\taskS\_nodupn.log';       done='=== NODUPN DONE ===' },
  @{ task='nds_nodupx';       log='F:\nds\output\taskS\_nodupx.log';       done='=== NODUPX DONE ===' },
  @{ task='nds_final_exif2';  log='F:\nds\output\taskS\_final_exif2.log';  done='=== FINAL EXIF2 DONE ===' },
  @{ task='nds_nse26';        log='F:\nds\output\taskS\_nse26.log';        done='=== NSE26 DONE ===' },
  @{ task='nds_segpath';      log='F:\nds\output\taskS\_segpath.log';      done='=== SEGPATH DONE ===' },
  @{ task='nds_segpath2';     log='F:\nds\output\taskS\_segpath2.log';     done='=== SEGPATH2 DONE ===' },
  @{ task='nds_segpath3';     log='F:\nds\output\taskS\_segpath3.log';     done='=== SEGPATH3 DONE ===' },
  @{ task='nds_segpath4';     log='F:\nds\output\taskS\_segpath4.log';     done='=== SEGPATH4 DONE ===' },
  @{ task='nds_exclfull';     log='F:\nds\output\taskS\_exclfull.log';     done='=== EXCLFULL DONE ===' },
  @{ task='nds_lvlw';         log='F:\nds\output\taskS\_lvlw.log';         done='=== LVLW DONE ===' },
  @{ task='nds_abnse27';      log='F:\nds\output\taskS\_abnse27.log';      done='=== ABNSE27 DONE ===' },
  @{ task='nds_vlmg';         log='F:\nds\output\taskS\_vlmg.log';         done='=== VLMG DONE ===' },
  @{ task='nds_trk';          log='F:\nds\output\taskS\_trk.log';          done='=== TRK DONE ===' },
  @{ task='nds_trk2';         log='F:\nds\output\taskS\_trk2.log';         done='=== TRK2 DONE ===' },
  @{ task='nds_trk3';         log='F:\nds\output\taskS\_trk3.log';         done='=== TRK3 DONE ===' },
  @{ task='nds_nse28';        log='F:\nds\output\taskS\_nse28.log';        done='=== NSE28 DONE ===' },
  @{ task='nds_final11';      log='F:\nds\output\taskS\_final11.log';      done='=== FINAL11 DONE ===' },
  @{ task='nds_final11h';     log='F:/nds/output/taskS/_final11h.log';     done='=== FINAL11H DONE ===' },
  @{ task='nds_noduph';       log='F:/nds/output/taskS/_noduph.log';       done='=== NODUPH DONE ===' }
  @{ task='nds_span_ab';      log='F:/nds/output/taskS/_span_ab.log';      done='=== SPAN AB DONE ===' }
  @{ task='nds_final_span';   log='F:/nds/output/taskS/_final_span.log';   done='=== FINAL SPAN DONE ===' }
  @{ task='nds_slottrack_ab'; log='F:/nds/output/taskS/_slottrack_ab.log'; done='=== SLOTTRACK AB DONE ===' },
  # 27.12: §6.411 — карты туши на всех листах
  @{ task='nds_rgmaps';      log='F:\nds\output\taskS\_rgmaps.log';      done='=== RGMAPS DONE ===' },
  @{ task='nds_rgchain';     log='F:\nds\output\taskS\_rgchain.log';     done='=== RGCHAIN DONE ===' },
  @{ task='nds_rgm';         log='F:\nds\output\taskS\_rgm.log';         done='=== RGM DONE ===' },
  @{ task='nds_rgp';         log='F:\nds\output\taskS\_rgp.log';         done='=== RGP DONE ===' },
  @{ task='nds_rgrev';       log='F:\nds\output\taskS\_rgrev.log';       done='=== RGREV DONE ===' },
  @{ task='nds_rgx';         log='F:\nds\output\taskS\_rgx.log';         done='=== RGX DONE ===' },
  @{ task='nds_rgy';         log='F:\nds\output\taskS\_rgy.log';         done='=== RGY DONE ===' },
  @{ task='nds_rgz';         log='F:\nds\output\taskS\_rgz.log';         done='=== RGZ DONE ===' },
  @{ task='nds_rgab';        log='F:\nds\output\taskS\_rgab.log';        done='=== RGAB DONE ===' }
)
foreach ($j in $jobs) {
  $t = Get-ScheduledTask -TaskName $j.task -ErrorAction SilentlyContinue
  if (-not $t) { continue }
  $finished = (Test-Path $j.log) -and (Select-String -Path $j.log -Pattern $j.done -SimpleMatch -Quiet)
  if ($finished) { continue }
  if ($t.State -eq 'Running') { continue }
  Say "$($j.task): не Running и маркера конца нет — запускаю заново (state=$($t.State))"
  Start-ScheduledTask -TaskName $j.task
}
