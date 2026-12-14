"""Training and evaluation entry point for the CoSMo main method."""
from pathlib import Path
from datetime import datetime

from all_parse import parse_args


def main(args):
    import torch
    import pytorch_lightning as pl
    from pytorch_lightning.callbacks import EarlyStopping, LearningRateMonitor, ModelCheckpoint
    from pytorch_lightning.loggers import TensorBoardLogger
    from data.data_interface import DInterface
    from model.model_interface_atten import MInterfaceCa
    from utils.util import load_llm

    pl.seed_everything(args.seed)
    args.log_dir = str(Path(args.log_dir) / datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    Path(args.log_dir).mkdir(parents=True, exist_ok=False)
    tokenizer, backbone = load_llm(args)
    data = DInterface(llm_tokenizer=tokenizer, **vars(args))
    model = MInterfaceCa(tokenizer, backbone.model, **vars(args))
    if args.ckpt_path:
        # Load only checkpoints from a trusted source.
        checkpoint = torch.load(args.ckpt_path, map_location='cpu', weights_only=False)
        result = model.load_state_dict(checkpoint['state_dict'], strict=False)
        critical_missing = [name for name in result.missing_keys
                            if 'lora_' in name or 'cross_attn_module' in name
                            or name == 'model.alpha']
        if critical_missing or result.unexpected_keys:
            raise ValueError(f'Checkpoint mismatch: {critical_missing}, {result.unexpected_keys}')
        print(f'Loaded checkpoint: {args.ckpt_path}')

    max_steps = max(1, len(data.trainset) * args.max_epochs //
                    (args.accumulate_grad_batches * args.batch_size))
    callbacks = [
        EarlyStopping(monitor='metric', mode='max', patience=3, min_delta=0.0005),
        ModelCheckpoint(monitor='metric', mode='max', dirpath=args.log_dir,
                        filename='{epoch:02d}-{metric:.4f}', save_top_k=-1,
                        save_last=True, every_n_epochs=1),
        LearningRateMonitor(logging_interval='step'),
    ]
    trainer = pl.Trainer(
        accelerator=args.accelerator, devices=args.devices, precision=args.precision,
        max_epochs=args.max_epochs, max_steps=max_steps,
        accumulate_grad_batches=args.accumulate_grad_batches,
        num_sanity_val_steps=args.num_sanity_val_steps,
        callbacks=callbacks, logger=TensorBoardLogger(save_dir=args.log_dir),
    )
    if args.mode == 'train':
        trainer.fit(model=model, datamodule=data)
    else:
        trainer.test(model=model, datamodule=data)


if __name__ == '__main__':
    main(parse_args())
