import os
import torch
import torch.utils.data as torchdata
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
from option import args
import template
import quantizer

if args.template is not None:
    template.set_template(args)

if not os.path.exists(args.cv_dir):
    os.system("mkdir " + args.cv_dir)
utils.save_args(__file__, args)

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

        yk = core_gt.forward(x)

        loss_func = loss.create_loss_func(args.loss)

        batch_loss = loss_func(yf, yk)
        total_kd_loss += batch_loss

        weight_constraint_loss = core_quantizer.force() * args.weights_constraint_weight
        batch_loss += weight_constraint_loss

        optim.zero_grad()
        batch_loss.backward()

        optim.step()

        total_loss += batch_loss
        total_weight_constraint_loss += weight_constraint_loss

    g_mean = g / n

    print(f"[info] E: {epoch} | P: {g_mean:.3f} | LOSS: {total_loss:.3f} | KD LOSS: {total_kd_loss:.3f} | WEIGHT CONSTRAINT LOSS: {total_weight_constraint_loss:.3f}")

def test(epoch):
    g = 0
    n = 0
    core.eval()
    #walk through the test set
    for batch_idx, (x, yt) in tqdm.tqdm(enumerate(XYtest), total=len(XYtest)):
        x  = x.cuda()
        yt = yt.cuda()

        with torch.no_grad():
            core_quantizer.quantize()
            yf = core.forward(x)
            core_quantizer.revert()
        
        gi = evaluation.calculate(args.eval_tag, yf, yt)
        g += gi
        n += yt.shape[0]

    g_mean = g / n
    print(f"[info] TS - P: {g_mean:.4f}")

    torch.save(core.state_dict(), args.cv_dir + f"/ckpt_E_{epoch}_P_{g_mean:.3f}.t7")

print(f"[info] custom quantized weight set constraint weighted loss factor: {args.weights_constraint_weight}")
print(f"[info] load trainset '{args.trainset_tag}' from {args.trainset_dir}")
trainset = data.load_trainset(args)
XYtrain = torchdata.DataLoader(trainset, batch_size=args.batch_train, shuffle=True, num_workers=1)

n_sample = len(trainset)
print(f"[info] trainset contains {n_sample} samples")

# load test data
print(f"[info] load testset '{args.testset_tag}' from {args.testset_dir}")
testset = data.load_testset(args)
XYtest = torchdata.DataLoader(testset, batch_size=args.batch_test, shuffle=False, num_workers=1)

core_gt = model.config(args)
core_gt.cuda()

core = model.config(args)
core.cuda()

core_quantizer = quantizer.config(core, args)

all_params = []
all_params += core.parameters()

optim = optimizer.create_optimizer(all_params, args)
lr_scheduler = utils.LrScheduler(optim, args.lr, args.lr_decay_ratio, args.epoch_step)

for epoch in range(args.start_epoch, args.max_epochs+1):
    lr_scheduler.adjust_learning_rate(epoch)

    if epoch % 10 == 0:
        test(epoch)

    train(epoch)