import os
import shutil
import time

def save_args(__file__, args):

    timestamp = str(int(time.time()))
    cv_dir = os.path.join("backup", args.cv_dir + "_" + timestamp)

    if not os.path.exists(cv_dir):
        os.system("mkdir " + cv_dir)

    shutil.copy(os.path.basename(__file__), cv_dir)
    with open(cv_dir + "/args.txt", "w") as f:
        f.write(str(args))

    return cv_dir

class LrScheduler:
    def __init__(self, optimizer, base_lr, lr_decay_ratio, epoch_step):
        self.base_lr = base_lr
        self.lr_decay_ratio = lr_decay_ratio
        self.epoch_step = epoch_step
        self.optimizer = optimizer

    def adjust_learning_rate(self, epoch):
        """Sets the learning rate to the initial LR decayed by 10 every 30 epochs"""
        lr = self.base_lr * (self.lr_decay_ratio ** (epoch // self.epoch_step))
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = lr
            if epoch % self.epoch_step==0:
                print(f"[info] Setting learning_rate to {lr:.2E}")