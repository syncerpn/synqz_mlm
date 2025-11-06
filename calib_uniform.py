import torch
import torch.backends.cudnn as cudnn
cudnn.benchmark = True
import tqdm

#custom modules
import data
import evaluation
import model
import quantizer
import qact
from option import parser

import math

parser.add_argument("--nbits", type=int, default=8, help="bitwidth")
parser.add_argument("--write_config", type=str, default="", help="save config file")

args = parser.parse_args()

core = model.config(args)
core.cuda()

core_quantizer = quantizer.config(core, args) if args.quantizer else None

core_params = dict(core.named_parameters())

qmax = 2 ** (args.nbits - 1)

data = {}

for name in core_params:
    pmin = core_params[name].min().item()
    pmax = core_params[name].max().item()
    step = round(math.log2(qmax / max(abs(pmin), pmax)))
    print(f"{name}: {pmin:.4f} ~ {pmax:.4f} ~ {step}")
    data[name] = step

if args.write_config:
    with open(args.write_config, "w") as f:
        for name in data:
            f.write(f"{name} uniform {args.nbits} {data[name]}\n")