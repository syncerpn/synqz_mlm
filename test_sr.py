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
args = parser.parse_args()

def test():
    core.eval()
    perf_fs = []

    with torch.no_grad():
        for name in core_quantizers:
            core_quantizers[name].quantize()

    for x, yt in tqdm.tqdm(XYtest):
        x  = x.cuda()
        yt = yt.cuda()

        with torch.no_grad():
            yf = core.forward(x)
    
        perf_f = evaluation.calculate(args.eval_tag, yf, yt)
        perf_fs.append(perf_f.cpu().item())

    mean_perf_f = sum(perf_fs) / len(perf_fs)

    with torch.no_grad():
        for name in core_quantizers:
            core_quantizers[name].revert()

    print(f"[info] TS - P: {mean_perf_f:.4f}")

# load test data
print(f"[info] load testset '{args.testset_tag}' from {args.testset_dir}")
testset = data.load_testset(args)
XYtest = torch.utils.data.DataLoader(testset, batch_size=args.batch_test, shuffle=False, num_workers=4, pin_memory=True)

core = model.config(args)
core.cuda()

core_quantizers = quantizer.config(core, args) if args.quantizer else {}
qact_quantizers = qact.config(core, args) if args.qact else {}

test()