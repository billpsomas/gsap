import argparse
import ast


def get_default_params(model_name):
    # Params from paper (https://arxiv.org/pdf/2103.00020.pdf)
    model_name = model_name.lower()
    if "vit" in model_name:
        return {"lr": 5.0e-4, "beta1": 0.9, "beta2": 0.98, "eps": 1.0e-6}
    else:
        return {"lr": 5.0e-4, "beta1": 0.9, "beta2": 0.999, "eps": 1.0e-8}


class ParseKwargs(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        kw = {}
        for value in values:
            key, value = value.split('=')
            try:
                kw[key] = ast.literal_eval(value)
            except ValueError:
                kw[key] = str(value)  # fallback to string (avoid need to escape on command line)
        setattr(namespace, self.dest, kw)


def parse_args(args):
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--train-data",
        type=str,
        default=None,
        help="Path to file(s) with training data. When using webdataset, multiple datasources can be combined using the `::` separator.",
    )
    parser.add_argument(
        "--train-data-upsampling-factors",
        type=str,
        default=None,
        help=(
            "When using multiple data sources with webdataset and sampling with replacement, this can be used to upsample specific data sources. "
            "Similar to --train-data, this should be a string with as many numbers as there are data sources, separated by `::` (e.g. 1::2::0.5) "
            "By default, datapoints are sampled uniformly regardless of the dataset sizes."
        )
    )
    parser.add_argument(
        "--val-data",
        type=str,
        default=None,
        help="Path to file(s) with validation data",
    )
    parser.add_argument(
        "--train-num-samples",
        type=int,
        default=None,
        help="Number of samples in dataset. Required for webdataset if not available in info file.",
    )
    parser.add_argument(
        "--val-num-samples",
        type=int,
        default=None,
        help="Number of samples in dataset. Useful for webdataset if not available in info file.",
    )
    parser.add_argument(
        "--dataset-type",
        choices=["webdataset", "csv", "synthetic", "auto"],
        default="auto",
        help="Which type of dataset to process."
    )
    parser.add_argument(
        "--dataset-resampled",
        default=False,
        action="store_true",
        help="Whether to use sampling with replacement for webdataset shard selection."
    )
    parser.add_argument(
        "--csv-separator",
        type=str,
        default="\t",
        help="For csv-like datasets, which separator to use."
    )
    parser.add_argument(
        "--csv-img-key",
        type=str,
        default="filepath",
        help="For csv-like datasets, the name of the key for the image paths."
    )
    parser.add_argument(
        "--csv-caption-key",
        type=str,
        default="title",
        help="For csv-like datasets, the name of the key for the captions."
    )
    parser.add_argument(
        "--imagenet-val",
        type=str,
        default=None,
        help="Path to imagenet val set for conducting zero shot evaluation.",
    )
    parser.add_argument(
        "--imagenet-v2",
        type=str,
        default=None,
        help="Path to imagenet v2 for conducting zero shot evaluation.",
    )
    parser.add_argument(
        "--cache-dir",
        type=str,
        default=None,
        help="Override system default cache path for model & tokenizer file downloads.",
    )
    parser.add_argument(
        "--logs",
        type=str,
        default="./logs/",
        help="Where to store tensorboard logs. Use None to avoid storing logs.",
    )
    parser.add_argument(
        "--log-local",
        action="store_true",
        default=False,
        help="log files on local master, otherwise global master only.",
    )
    parser.add_argument(
        "--name",
        type=str,
        default=None,
        help="Optional identifier for the experiment when storing logs. Otherwise use current time.",
    )
    parser.add_argument(
        "--workers", type=int, default=4, help="Number of dataloader workers per GPU."
    )
    parser.add_argument(
        "--batch-size", type=int, default=64, help="Batch size per GPU."
    )
    parser.add_argument(
        "--epochs", type=int, default=32, help="Number of epochs to train for."
    )
    parser.add_argument(
        "--epochs-cooldown", type=int, default=None,
        help="When scheduler w/ cooldown used, perform cooldown from total_epochs - cooldown_epochs onwards."
    )
    parser.add_argument("--lr", type=float, default=None, help="Learning rate.")
    parser.add_argument("--beta1", type=float, default=None, help="Adam beta 1.")
    parser.add_argument("--beta2", type=float, default=None, help="Adam beta 2.")
    parser.add_argument("--eps", type=float, default=None, help="Adam epsilon.")
    parser.add_argument("--wd", type=float, default=0.2, help="Weight decay.")
    parser.add_argument("--momentum", type=float, default=None, help="Momentum (for timm optimizers).")
    parser.add_argument(
        "--warmup", type=int, default=10000, help="Number of steps to warmup for."
    )
    parser.add_argument(
        "--opt", type=str, default='adamw',
        help="Which optimizer to use. Choices are ['adamw', or any timm optimizer 'timm/{opt_name}']."
    )
    parser.add_argument(
        "--use-bn-sync",
        default=False,
        action="store_true",
        help="Whether to use batch norm sync.")
    parser.add_argument(
        "--skip-scheduler",
        action="store_true",
        default=False,
        help="Use this flag to skip the learning rate decay.",
    )
    parser.add_argument(
        "--lr-scheduler",
        type=str,
        default='cosine',
        help="LR scheduler. One of: 'cosine', 'const' (constant), 'const-cooldown' (constant w/ cooldown). Default: cosine",
    )
    parser.add_argument(
        "--lr-cooldown-end", type=float, default=0.0,
        help="End learning rate for cooldown schedule. Default: 0"
    )
    parser.add_argument(
        "--lr-cooldown-power", type=float, default=1.0,
        help="Power for polynomial cooldown schedule. Default: 1.0 (linear decay)"
    )
    parser.add_argument(
        "--save-frequency", type=int, default=1, help="How often to save checkpoints."
    )
    parser.add_argument(
        "--save-most-recent",
        action="store_true",
        default=False,
        help="Always save the most recent model trained to epoch_latest.pt.",
    )
    parser.add_argument(
        "--zeroshot-frequency", type=int, default=2, help="How often to run zero shot."
    )
    parser.add_argument(
        "--val-frequency", type=int, default=1, help="How often to run evaluation with val data."
    )
    parser.add_argument(
        "--resume",
        default=None,
        type=str,
        help="path to latest checkpoint (default: none)",
    )
    parser.add_argument(
        "--precision",
        choices=["amp", "amp_bf16", "amp_bfloat16", "bf16", "fp16", "pure_bf16", "pure_fp16", "fp32"],
        default="amp",
        help="Floating point precision."
    )
    parser.add_argument(
        "--model",
        type=str,
        default="RN50",
        help="Name of the vision backbone to use.",
    )
    parser.add_argument(
        "--pretrained",
        default='',
        type=str,
        help="Use a pretrained CLIP model weights with the specified tag or file path.",
    )
    parser.add_argument(
        "--pretrained-image",
        default=False,
        action='store_true',
        help="Load imagenet pretrained weights for image tower backbone if available.",
    )
    parser.add_argument(
        "--lock-image",
        default=False,
        action='store_true',
        help="Lock full image tower by disabling gradients.",
    )
    parser.add_argument(
        "--lock-image-unlocked-groups",
        type=int,
        default=0,
        help="Leave last n image tower layer groups unlocked.",
    )
    parser.add_argument(
        "--lock-image-freeze-bn-stats",
        default=False,
        action='store_true',
        help="Freeze BatchNorm running stats in image tower for any locked layers.",
    )
    parser.add_argument(
        '--image-mean', type=float, nargs='+', default=None, metavar='MEAN',
        help='Override default image mean value of dataset')
    parser.add_argument(
        '--image-std', type=float, nargs='+', default=None, metavar='STD',
        help='Override default image std deviation of of dataset')
    parser.add_argument(
        '--image-interpolation',
        default=None, type=str, choices=['bicubic', 'bilinear', 'random'],
        help="Override default image resize interpolation"
    )
    parser.add_argument(
        '--image-resize-mode',
        default=None, type=str, choices=['shortest', 'longest', 'squash'],
        help="Override default image resize (& crop) mode during inference"
    )
    parser.add_argument('--aug-cfg', nargs='*', default={}, action=ParseKwargs)
    parser.add_argument(
        "--grad-checkpointing",
        default=False,
        action='store_true',
        help="Enable gradient checkpointing.",
    )
    parser.add_argument(
        "--local-loss",
        default=False,
        action="store_true",
        help="calculate loss w/ local features @ global (instead of realizing full global @ global matrix)"
    )
    parser.add_argument(
        "--gather-with-grad",
        default=False,
        action="store_true",
        help="enable full distributed gradient for feature gather"
    )
    parser.add_argument(
        '--force-context-length', type=int, default=None,
        help='Override default context length'
    )
    parser.add_argument(
        '--force-image-size', type=int, nargs='+', default=None,
        help='Override default image size'
    )
    parser.add_argument(
        "--force-quick-gelu",
        default=False,
        action='store_true',
        help="Force use of QuickGELU activation for non-OpenAI transformer models.",
    )
    parser.add_argument(
        "--force-patch-dropout",
        default=None,
        type=float,
        help="Override the patch dropout during training, for fine tuning with no dropout near the end as in the paper",
    )
    parser.add_argument(
        "--force-custom-text",
        default=False,
        action='store_true',
        help="Force use of CustomTextCLIP model (separate text-tower).",
    )
    parser.add_argument(
        "--torchscript",
        default=False,
        action='store_true',
        help="torch.jit.script the model, also uses jit version of OpenAI models if pretrained=='openai'",
    )
    parser.add_argument(
        "--torchcompile",
        default=False,
        action='store_true',
        help="torch.compile() the model, requires pytorch 2.0 or later.",
    )
    parser.add_argument(
        "--trace",
        default=False,
        action='store_true',
        help="torch.jit.trace the model for inference / eval only",
    )
    parser.add_argument(
        "--accum-freq", type=int, default=1, help="Update the model every --acum-freq steps."
    )
    parser.add_argument(
        "--device", default="cuda", type=str, help="Accelerator to use."
    )
    # arguments for distributed training
    parser.add_argument(
        "--dist-url",
        default=None,
        type=str,
        help="url used to set up distributed training",
    )
    parser.add_argument(
        "--dist-backend",
        default=None,
        type=str,
        help="distributed backend. \"nccl\" for GPU, \"hccl\" for Ascend NPU"
    )
    parser.add_argument(
        "--report-to",
        default='',
        type=str,
        help="Options are ['wandb', 'tensorboard', 'wandb,tensorboard']"
    )
    parser.add_argument(
        "--wandb-notes",
        default='',
        type=str,
        help="Notes if logging with wandb"
    )
    parser.add_argument(
        "--wandb-project-name",
        type=str,
        default='open-clip',
        help="Name of the project if logging with wandb.",
    )
    parser.add_argument(
        "--debug",
        default=False,
        action="store_true",
        help="If true, more information is logged."
    )
    parser.add_argument(
        "--copy-codebase",
        default=False,
        action="store_true",
        help="If true, we copy the entire base on the log directory, and execute from there."
    )
    parser.add_argument(
        "--horovod",
        default=False,
        action="store_true",
        help="Use horovod for distributed training."
    )
    parser.add_argument(
        "--ddp-static-graph",
        default=False,
        action='store_true',
        help="Enable static graph optimization for DDP in PyTorch >= 1.11.",
    )
    parser.add_argument(
        "--no-set-device-rank",
        default=False,
        action="store_true",
        help="Don't set device index from local rank (when CUDA_VISIBLE_DEVICES restricted to one per proc)."
    )
    parser.add_argument(
        "--seed", type=int, default=0, help="Default random seed."
    )
    parser.add_argument(
        "--grad-clip-norm", type=float, default=None, help="Gradient clip."
    )
    parser.add_argument(
        "--lock-text",
        default=False,
        action='store_true',
        help="Lock full text tower by disabling gradients.",
    )
    parser.add_argument(
        "--lock-text-unlocked-layers",
        type=int,
        default=0,
        help="Leave last n text tower layer groups unlocked.",
    )
    parser.add_argument(
        "--lock-text-freeze-layer-norm",
        default=False,
        action='store_true',
        help="Freeze LayerNorm running stats in text tower for any locked layers.",
    )
    parser.add_argument(
        "--log-every-n-steps",
        type=int,
        default=100,
        help="Log every n steps to tensorboard/console/wandb.",
    )
    parser.add_argument(
        "--coca-caption-loss-weight",
        type=float,
        default=2.0,
        help="Weight assigned to caption loss in CoCa."
    )
    parser.add_argument(
        "--coca-contrastive-loss-weight",
        type=float,
        default=1.0,
        help="Weight assigned to contrastive loss when training CoCa."
    )
    parser.add_argument(
        "--remote-sync",
        type=str,
        default=None,
        help="Optinoally sync with a remote path specified by this arg",
    )
    parser.add_argument(
        "--remote-sync-frequency",
        type=int,
        default=300,
        help="How frequently to sync to a remote directly if --remote-sync is not None.",
    )
    parser.add_argument(
        "--remote-sync-protocol",
        choices=["s3", "fsspec"],
        default="s3",
        help="How to do the remote sync backup if --remote-sync is not None.",
    )
    parser.add_argument(
        "--delete-previous-checkpoint",
        default=False,
        action="store_true",
        help="If true, delete previous checkpoint after storing a new one."
    )
    parser.add_argument(
        "--distill-model",
        default=None,
        help='Which model arch to distill from, if any.'
    )
    parser.add_argument(
        "--distill-pretrained",
        default=None,
        help='Which pre-trained weights to distill from, if any.'
    )
    parser.add_argument(
        "--use-bnb-linear",
        default=None,
        help='Replace the network linear layers from the bitsandbytes library. '
        'Allows int8 training/inference, etc.'
    )
    parser.add_argument(
        "--siglip",
        default=False,
        action="store_true",
        help='Use SigLip (sigmoid) loss.'
    )
    parser.add_argument(
        "--loss-dist-impl",
        default=None,
        type=str,
        help='A string to specify a specific distributed loss implementation.'
    )

    # SGAP related args
    parser.add_argument(
        "--sgap",
        default=False,
        action="store_true",
        help='Use SGAP loss.'
    )
    parser.add_argument(
        "--sgap-tau", 
        type=float, 
        default=1e-3
    )
    parser.add_argument(
        "--sgap-shard",
        default=False,
        action="store_true",
        help="Split the flatten-global SGAP's per-positive rank terms across ranks (each rank keeps the "
             "full gathered score matrix). Mathematically identical loss and gradient, ~1/world_size "
             "of the loss compute. Requires global gathering (no --local-loss) and --sgap-drop 0."
    )
    parser.add_argument(
        "--sgap-per-query",
        default=False,
        action="store_true",
        help="Rank PER QUERY over the batch (K=N, one positive, O(N^2)) instead of "
             "flattening the N x N matrix into a single ranking (K=N^2, N positives, "
             "O(N^3)). The per-query form is what Giorgos's MoCo SGAP trains from "
             "scratch with; the flattened form dilutes each positive's gradient over "
             "~N^2 terms. Needs no --sgap-chunk."
    )
    parser.add_argument(
        "--sgap-fp32-matmul",
        default=False,
        action="store_true",
        help="Run the similarity matmul itself in fp32 (autocast disabled), not just "
             "cast the logits afterwards. bf16 matmul collapses scores into ties "
             "(2635 vs 261529 distinct values measured), and a ranking loss reads a "
             "tie as sigmoid(0)=0.5. --sgap-fp32 casts too late to fix this."
    )
    parser.add_argument(
        "--clip-sgap-sched",
        default=False,
        action="store_true",
        help="Use ClipSGAPScheduledLoss: loss = (1-lam)*InfoNCE + lam*SGAP with lam "
             "ramped 0 -> --sched-lam-max between --sched-warmup-epochs and "
             "--sched-ramp-end. At lam_max=1.0 the objective becomes PURE SGAP."
    )
    parser.add_argument("--sched-warmup-epochs", type=int, default=4,
                        help="Epochs of pure InfoNCE before SGAP starts ramping in.")
    parser.add_argument("--sched-ramp-end", type=int, default=12,
                        help="Epoch at which lam reaches --sched-lam-max.")
    parser.add_argument("--sched-lam-max", type=float, default=1.0,
                        help="Final SGAP weight. 1.0 = pure SGAP (InfoNCE fully removed).")
    parser.add_argument("--sched-type", type=str, default="cosine", choices=["cosine", "linear"])
    parser.add_argument("--sched-tau-start", type=float, default=0.2)
    parser.add_argument("--sched-tau-end", type=float, default=1e-3,
                        help="Set equal to --sched-tau-start to hold tau constant.")
    parser.add_argument("--sched-drop-start", type=float, default=0.0)
    parser.add_argument("--sched-drop-end", type=float, default=0.95,
                        help="Set equal to --sched-drop-start to hold drop constant.")
    parser.add_argument("--sched-symmetric-sgap", default=False, action="store_true")
    parser.add_argument(
        "--sgap-scale-mode",
        type=str,
        default="learned",
        choices=["learned", "detach", "raw"],
        help="How SGAP consumes logit_scale. 'learned' (default) = current behaviour; "
             "'detach' = scale sharpens but gets no gradient from SGAP; "
             "'raw' = SGAP sees bare cosine (scale fixed to 1.0). Any auxiliary "
             "InfoNCE term always keeps the learned scale."
    )
    parser.add_argument(
        "--sgap-chunk",
        type=int,
        default=0,
        help="If >0, compute SGAP in chunks of this many positives under gradient "
             "checkpointing. Mathematically identical, but peak memory drops from "
             "O(Q*M) to O(chunk*M). Needed to fit large global batches on 64GB GPUs. "
             "Default 0 = original unchunked implementation."
    )
    parser.add_argument(
        "--sgap-drop", 
        type=float, 
        default=0.00
    )
    parser.add_argument(
        "--sgap-tau-ref",
        type=float,
        default=0.0,
        help='If >0, rescale the SGAP loss by (tau/tau_ref)**power so that changing '
             '--sgap-tau changes ONLY the surrogate sharpness and not the effective '
             'step size (every SGAP gradient carries a 1/tau factor). Set to the '
             'production tau (e.g. 0.1) to keep that tau bit-identical. 0 = legacy off.'
    )
    parser.add_argument(
        "--sgap-tau-ref-power",
        type=float,
        default=0.73,
        help='Exponent for --sgap-tau-ref. Geometry-dependent; measured 0.597 at '
             'gallery 256, 0.73 at 1024, 0.853 at 4096.'
    )
    parser.add_argument(
        "--sgap-agg", type=str, default="ap", choices=["ap", "logmean", "logap", "boxcox", "pow"],
        help="How the per-positive soft precisions are aggregated. 'ap': 1 - mean(prec), the soft global AP. "
             "'logmean': -mean(log prec), the log of the geometric mean: keeps pulling badly ranked positives "
             "(weight ~1/rank instead of AP's ~1/rank^2), like InfoNCE's per-row -log p. "
             "'logap': -log(mean prec), steep near AP~1/N; under Adam this is only an eps schedule (eps*AP)."
    )
    parser.add_argument(
        "--sgap-tau-start", type=float, default=0.0,
        help="If >0, soft-to-sharp tau warmup: cosine from this value down to --sgap-tau over "
             "--sgap-tau-warmup-steps optimizer steps, then hold. Motivation: at tau 0.02 the gradient after one "
             "epoch is incoherent across batches (cos 0.13) while at tau 0.1 it is coherent (0.82)."
    )
    parser.add_argument("--sgap-tau-warmup-steps", type=int, default=0)
    parser.add_argument(
        "--sgap-gamma", type=float, default=0.0,
        help="For --sgap-agg boxcox: loss = (1 - mean prec^gamma)/gamma. gamma 0 = -mean log prec, gamma 1 = 1 - AP. For --sgap-agg pow: loss = 1 - mean prec^gamma (PNP-Dq with alpha = gamma, with --rank-pos exclude or one positive per query)."
    )
    parser.add_argument("--sgap-gamma-ramp-start", type=int, default=0,
                        help="For boxcox: ramp gamma linearly from --sgap-gamma to 1 between these optimizer steps (0,0 = fixed).")
    parser.add_argument("--sgap-gamma-ramp-end", type=int, default=0)
    parser.add_argument(
        "--sgap-per-query-weight", type=float, default=0.0,
        help="If >0, add this weight times the symmetric per-query ranking loss (image rows and text columns, one positive "
             "each, same --sgap-agg) to the flatten-global loss. --sgap-per-query alone replaces the global loss by it."
    )
    parser.add_argument(
        "--rank-scope", type=str, default="global", choices=["global", "query"],
        help="Loss design space (SGAP family): rank each positive against the whole batch (global) or only its row and "
             "column (query; the same as --sgap-per-query).")
    parser.add_argument(
        "--rank-kernel", type=str, default="sigmoid", choices=["sigmoid", "exp"],
        help="Soft 'q above p' kernel: sigmoid((s_q - s_p)/tau) on raw cosines, or exp(s_q - s_p) on the scaled logits "
             "(InfoNCE's kernel; pair it with --sgap-scale-mode learned to use the learned temperature).")
    parser.add_argument(
        "--rank-pos", type=str, default="include", choices=["include", "exclude"],
        help="Global scope only: count the other positives ranked above p (AP structure) or rank p against the negatives "
             "only (log(1 + R-) with --sgap-agg logmean, reciprocal rank with ap).")
    parser.add_argument(
        "--sgap-fp32",
        default=False,
        action="store_true",
        help='Compute the SGAP surrogate in fp32 even under amp_bf16/amp autocast. '
             'bf16 keeps only 8 mantissa bits, so at |logit|~100 adjacent scores are '
             '0.5 apart, which is the same order as the ranking margins themselves.'
    )
    parser.add_argument(
        "--mix-modalities",
        default=False,
        action="store_true",
        help='Mix modalities for SGAP loss.'
    )
    parser.add_argument(
        "--rankclip",
        default=False,
        action="store_true",
        help="Use RankCLIP loss (in-modal + cross-modal ListMLE ranking terms).",
    )
    parser.add_argument(
        "--rankclip-lambda1",
        type=float,
        default=1.0,
        help="RankCLIP in-modal rank loss gate. Set to 0 to disable. Default: 1.0.",
    )
    parser.add_argument(
        "--rankclip-lambda2",
        type=float,
        default=1.0,
        help="RankCLIP cross-modal rank loss gate. Set to 0 to disable. Default: 1.0.",
    )
    parser.add_argument(
        "--rankclip-weight",
        type=float,
        default=None,
        help=(
            "Fixed rank_weight for RankCLIP, bypassing the curriculum schedule. "
            "Recommended for fine-tuning (e.g. 1.0) to ensure gradient signal from epoch 0. "
            "If not set, uses the original schedule: clip(3*(epoch-1)/(epochs-1), 0, 2)."
        ),
    )
    parser.add_argument(
        "--sap",
        default=False,
        action="store_true",
        help="Use SmoothAP loss (cross-modal Average Precision with sigmoid smoothing).",
    )
    parser.add_argument(
        "--sap-tau",
        type=float,
        default=0.01,
        help="Temperature for SmoothAP sigmoid smoothing. Default: 0.01.",
    )
    parser.add_argument(
        "--aux-clip-loss",
        default=False,
        action="store_true",
        help=(
            "Add a weighted InfoNCE (CLIP) term on top of the primary loss. "
            "Works with any primary loss (--rankclip, --sgap, --siglip, …)."
        ),
    )
    parser.add_argument(
        "--aux-clip-weight",
        type=float,
        default=1.0,
        help="Weight for the auxiliary InfoNCE term when --aux-clip-loss is used. Default: 1.0.",
    )
    args = parser.parse_args(args)

    if 'timm' not in args.opt:
        # set default opt params based on model name (only if timm optimizer not used)
        default_params = get_default_params(args.model)
        for name, val in default_params.items():
            if getattr(args, name) is None:
                setattr(args, name, val)

    return args
