"""Parse every command of scripts/finetune.sh and scripts/scratch.sh (DRY=1) and build its loss."""
import subprocess, sys, os
sys.path.insert(0, "src")
from open_clip_train.params import parse_args
from open_clip.factory import create_loss
ok = True
for script, losses in (("finetune", "infonce siglip ces msap pnp-ds pnp-dq gpnp-ds gpnp-dq gsap"), ("scratch", "infonce siglip gsap gsap-log gsap-anneal")):
    for L in losses.split():
        cmd = subprocess.run(["bash", f"scripts/{script}.sh"], env={**os.environ, "DRY": "1", "TRAIN_DATA": "X", "LOSS": L}, capture_output=True, text=True).stdout.split()
        argv = cmd[cmd.index("open_clip_train.main") + 1:]
        try:
            a = parse_args(argv); a.rank, a.world_size, a.horovod, a.distill = 0, 1, False, False
            loss = create_loss(a); inner = getattr(loss, "primary_loss", loss)
            d = {k: getattr(inner, k) for k in ("scope", "kernel", "pos_mode", "agg", "gamma", "gamma_ramp", "tau", "scale_mode", "shard", "chunk", "drop") if hasattr(inner, k)}
            print(f"OK   {script:8s} {L:12s} {type(loss).__name__:12s} {d}")
        except Exception as e:
            ok = False; print(f"FAIL {script:8s} {L:12s} {type(e).__name__}: {e}")
sys.exit(0 if ok else 1)
