import argparse
parser = argparse.ArgumentParser(description="Custom weight set fine-tuning (clean)", fromfile_prefix_chars="@")

#training hyper-param
parser.add_argument("--lr", type=float, help="learning rate")
parser.add_argument("--lr_decay_ratio", type=float, help="lr *= lr_decay_ratio after epoch_steps")

parser.add_argument("--start_epoch", type=int, default=0, help="starting point")
parser.add_argument("--epoch_step", type=int, help="epochs after which lr is decayed")
parser.add_argument("--epoch_test", type=int, default=10, help="valid/test every epoch_test epoches")
parser.add_argument("--max_epochs", type=int, help="total epochs to run")
parser.add_argument("--loss", type=str, help="loss function")

parser.add_argument("--optimizer", help="optimizer")

#data
parser.add_argument("--trainset_tag", type=str, help="trainset tag")
parser.add_argument("--trainset_dir", type=str, help="trainset dir")
parser.add_argument("--batch_train", type=int, help="train batch size")

parser.add_argument("--testset_tag", type=str, help="testset tag")
parser.add_argument("--testset_dir", type=str, help="testset dir")
parser.add_argument("--batch_test", type=int, help="test batch size")

#model
parser.add_argument("--core", type=str, help="core name")
parser.add_argument("--checkpoint", type=str, help="checkpoint to load core from")

#quantizer
parser.add_argument("--quantizer", type=str, help="quantizer")

#qact
parser.add_argument("--qact", type=str, help="activation quantizer")

#eval
parser.add_argument("--eval_tag", type=str, help="evaluation tag")

#force custom weight set loss factor
parser.add_argument("--weights_constraint_weight", type=float, help="weighted weights constraint loss")

#where to save training results
parser.add_argument("--cv_dir", help="checkpoint directory (models and logs are saved here)")
