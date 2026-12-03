"""Train NRIC-Net, A1-A3/C1-C2, or a Q3A/Q4 variant with the same BDA protocol."""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))



def get_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cfg', default=str(ROOT / 'changedetection/configs/vssm1/building_bda_xbd_nric.yaml'))
    parser.add_argument('--opts', nargs='+', default=None)
    parser.add_argument('--dataset', choices=['xBD'], default='xBD')
    parser.add_argument('--model_type', choices=['MambaBDA_Tiny'], default='MambaBDA_Tiny')
    for name, default in (
        ('train_dataset_path', ROOT / 'data/xBD/train'),
        ('train_data_list_path', ROOT / 'data/xBD/train_set.txt'),
        ('test_dataset_path', ROOT / 'data/xBD/test'),
        ('test_data_list_path', ROOT / 'data/xBD/test_set.txt'),
        ('model_param_path', ROOT / 'changedetection/saved_models'),
        ('encoder_pretrained_path', ROOT / 'pretrained_weight/vssm_tiny_0230_ckpt_epoch_262.pth')):
        parser.add_argument('--' + name, default=str(default))
    for name in ('max_iters', 'batch_size', 'crop_size', 'num_workers', 'eval_num_workers',
                 'checkpoint_interval_iters'):
        parser.add_argument('--' + name, type=int, default=None)
    parser.add_argument('--learning_rate', type=float, default=None)
    parser.add_argument('--weight_decay', type=float, default=None)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--run_name', default=None)
    parser.add_argument('--resume_training_path', default=None)
    parser.add_argument('--cpu', action='store_true', help='Debug only; official CUDA backbone needs CUDA kernels')
    return parser


def main(argv=None):
    args = get_parser().parse_args(argv)
    from changedetection.tasks.nric import NRICTrainer
    args.cuda = not args.cpu
    args.start_iter = 0
    trainer = NRICTrainer(args)
    try:
        return trainer.training()
    finally:
        trainer.close()


if __name__ == '__main__':
    main()
