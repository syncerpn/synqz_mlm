import torch
import torch.backends.cudnn as cudnn
cudnn.benchmark = True
import tqdm

#custom modules
import data
import evaluation
import loss
import model
import optimizer
import utils
import quantizer
import qact
from option import parser
args = parser.parse_args()
cv_dir = utils.save_args(__file__, args)

def train(epoch):
    g = 0
    n = 0
    core.train()
    core_gt.eval()

    total_loss = 0
    total_weight_constraint_loss = 0
    total_kd_loss = 0
    for batch_idx, (x, yt) in tqdm.tqdm(enumerate(XYtrain), total=len(XYtrain)):
        x  = x.cuda()
        yt = yt.cuda()
        
        yf = core.forward(x)

        gi = evaluation.calculate(args.eval_tag, yf, yt)
        g += gi
        n += yt.shape[0]

        with torch.no_grad():
            yk = core_gt.forward(x)

        loss_func = loss.create_loss_func(args.loss)

        batch_loss = loss_func(yf, yk)
        total_kd_loss += batch_loss

        weight_constraint_loss = sum(core_quantizers[name].distance() * args.weights_constraint_weight for name in core_quantizers)
        batch_loss += weight_constraint_loss

        optim.zero_grad()
        batch_loss.backward()

        optim.step()

        total_loss += batch_loss
        total_weight_constraint_loss += weight_constraint_loss

    g_mean = g / n * 100

    print(f"[info] E: {epoch} | P: {g_mean:.3f} | LOSS: {total_loss:.3f} | KD LOSS: {total_kd_loss:.3f} | WEIGHT CONSTRAINT LOSS: {total_weight_constraint_loss:.3f}")

def test(epoch):
    core.eval()
    g = 0
    n = 0

    with torch.no_grad():
        for name in core_quantizers:
            core_quantizers[name].quantize()

    for batch_idx, (x, yt) in tqdm.tqdm(enumerate(XYtest), total=len(XYtest)):
        x  = x.cuda()
        yt = yt.cuda()

        with torch.no_grad():
            yf = core.forward(x)
        
        gi = evaluation.calculate(args.eval_tag, yf, yt)
        g += gi
        n += yt.shape[0]

    with torch.no_grad():
        for name in core_quantizers:
            core_quantizers[name].revert()

    g_mean = g / n * 100
    print(f"[info] TS - P: {g_mean:.3f}")

    torch.save(core.state_dict(), f"{cv_dir}/ckpt_E_{epoch}_P_{g_mean:.3f}.t7")
    for name in core_quantizers:
        core_quantizers[name].save(f"{cv_dir}/ckpt_E_{epoch}_quantizer.{name}.t7")



print(f"[info] custom quantized weight set constraint weighted loss factor: {args.weights_constraint_weight}")
print(f"[info] load trainset '{args.trainset_tag}' from {args.trainset_dir}")
trainset = data.load_trainset(args)
XYtrain = torch.utils.data.DataLoader(trainset, batch_size=args.batch_train, shuffle=True, num_workers=1)

n_sample = len(trainset)
print(f"[info] trainset contains {n_sample} samples")

# load test data
print(f"[info] load testset '{args.testset_tag}' from {args.testset_dir}")
testset = data.load_testset(args)
XYtest = torch.utils.data.DataLoader(testset, batch_size=args.batch_test, shuffle=False, num_workers=4, pin_memory=True)

core_gt = model.config(args)
core_gt.cuda()

core = model.config(args)
core.cuda()

core_quantizers = quantizer.config(core, args) if args.quantizer else {}
qact_quantizers = qact.config(core, args) if args.qact else {}

all_params = []
all_params += core.parameters()
for name in core_quantizers:
    all_params += core_quantizers[name].parameters()

optim = optimizer.create_optimizer(all_params, args)
lr_scheduler = utils.LrScheduler(optim, args.lr, args.lr_decay_ratio, args.epoch_step)

for epoch in range(args.start_epoch, args.max_epochs+1):
    lr_scheduler.adjust_learning_rate(epoch)

    if epoch % args.epoch_test == 0:
        test(epoch)

    train(epoch)