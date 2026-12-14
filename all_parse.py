"""Portable command-line configuration for the CoSMo main method."""
from argparse import ArgumentParser
from pathlib import Path


def parse_args(argv=None):
    parser = ArgumentParser(description="Train or evaluate CoSMo")
    parser.add_argument('--mode', choices=['train', 'test'], default='train')
    parser.add_argument('--llm_path', required=True)
    parser.add_argument('--data_path', required=True)
    parser.add_argument('--mashup_cate')
    parser.add_argument('--api_cate')
    parser.add_argument('--prompt_path', default=str(Path(__file__).parent / 'prompt/pw_wo_name.txt'))
    parser.add_argument('--ckpt_path')
    parser.add_argument('--log_dir', default='./outputs')
    parser.add_argument('--accelerator', default='gpu')
    parser.add_argument('--devices', default=1, type=int)
    parser.add_argument('--precision', default='bf16-mixed')
    parser.add_argument('--seed', default=1337, type=int)
    parser.add_argument('--save', default='part', choices=['part', 'all'])
    parser.add_argument('--num_beams', default=10, type=int)
    parser.add_argument('--num_return_sequences', default=10, type=int)
    parser.add_argument('--at_k', nargs='+', default=[1, 3, 5, 10], type=int)
    parser.add_argument('--max_epochs', default=10, type=int)
    parser.add_argument('--num_sanity_val_steps', default=0, type=int)
    parser.add_argument('--batch_size', default=10, type=int)
    parser.add_argument('--valid_batch_size', default=4, type=int)
    parser.add_argument('--accumulate_grad_batches', default=16, type=int)
    parser.add_argument('--num_workers', default=8, type=int)
    parser.add_argument('--lr', default=2e-4, type=float)
    parser.add_argument('--lr_min_ratio', default=0.22, type=float)
    parser.add_argument('--warmup_lr_ratio', default=0.25, type=float)
    parser.add_argument('--warmup_step_ratio', default=0.14, type=float)
    parser.add_argument('--weight_decay', default=1e-6, type=float)
    parser.add_argument('--lora_r', default=8, type=int)
    parser.add_argument('--lora_alpha', default=32, type=int)
    parser.add_argument('--lora_dropout', default=0.05, type=float)
    parser.add_argument('--lr_ratio', default=5, type=int)
    parser.add_argument('--alpha', default=0.50, type=float)
    args = parser.parse_args(argv)
    args.multi_task = False
    args.method = 'ca'
    args.mashup_cate = args.mashup_cate or str(Path(args.data_path) / 'cate2id_mashup.json')
    args.api_cate = args.api_cate or str(Path(args.data_path) / 'cate2id_api.json')
    if args.mode == 'test' and not args.ckpt_path:
        parser.error('--ckpt_path is required in test mode')
    if args.num_beams < 1 or args.num_return_sequences != args.num_beams:
        parser.error('use equal, positive --num_beams and --num_return_sequences')
    if min(args.batch_size, args.valid_batch_size, args.accumulate_grad_batches,
           args.num_workers, args.max_epochs, args.devices) < 1:
        parser.error('batch sizes, accumulation, workers, epochs and devices must be positive')
    if any(k < 1 for k in args.at_k) or 5 not in args.at_k:
        parser.error('--at_k must contain positive values including 5 (checkpoint selection)')
    return args
