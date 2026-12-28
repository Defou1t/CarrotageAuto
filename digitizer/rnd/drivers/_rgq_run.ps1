# _rgq_run.ps1 — §6.419 критерий (б): NSE32 = NSE30 + выбор по кускам, хвостовым повтором. Ждёт rungraph/GO_PIECE.txt (после подключения `piece` в emit). UTF-8 с BOM.
$ts = 'F:/nds/output/taskS'; $pn = 'rn34x'
$tag = 'q'; $mode = 'NSE32'; $base = 'NSE30'; $basePkl = "$ts/rp_lvl_NSE30_tf.pkl"; $go = 'GO_PIECE.txt'; $lines = "$ts/rp_lvl/NSE30"
$level = "levelink=oof:$ts/level_ink_v7e"; $joint = "oof:$ts/joint_oof24"; $add = ",piece=oof:$ts/piece/oof,piecetau=0.1,piecejump=30,pieceprice=200,piecepass=2"
. "$ts/_rgt_core.ps1"
