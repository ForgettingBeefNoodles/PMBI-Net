"""PMBI-Net portable entry. CLI > task configuration > original defaults."""
import argparse
import importlib.util
import os
from pathlib import Path
import random
import numpy as np
import torch
PROJECT_ROOT = Path(__file__).resolve().parent

def parse_bool(value):
    if isinstance(value,bool): return value
    if value.lower() in ('true','1','yes'): return True
    if value.lower() in ('false','0','no'): return False
    raise argparse.ArgumentTypeError('Expected true/false or 1/0')

def build_parser():
    parser = argparse.ArgumentParser(description='PMBI-Net traffic flow forecasting')
    parser.add_argument('--config', default='configs/pmbi_hparams.py')
    parser.add_argument('--exp_key', default='PEMS04_96', help='Dataset and horizon, e.g. PEMS04_96')
    parser.add_argument('--model', choices=['PMBI_Net'], default='PMBI_Net')
    parser.add_argument('--is_training', type=int, choices=[0, 1], default=1)
    parser.add_argument('--root_path', default='./dataset/')
    parser.add_argument('--data_path')
    parser.add_argument('--data', choices=['PEMS', 'custom'])
    parser.add_argument('--features', choices=['M'], default='M')
    parser.add_argument('--target', default='OT')
    parser.add_argument('--freq', default='h')
    parser.add_argument('--embed', default='timeF')
    parser.add_argument('--seq_len', type=int, choices=[96], default=96)
    parser.add_argument('--label_len', type=int, default=0)
    parser.add_argument('--pred_len', type=int, default=96)
    parser.add_argument('--enc_in', type=int)
    parser.add_argument('--cycle', type=int)
    parser.add_argument('--model_type', choices=['mlp'], default='mlp')
    parser.add_argument('--use_revin', type=int, choices=[0, 1], default=1)
    parser.add_argument('--d_model', type=int, default=512)
    parser.add_argument('--dropout', type=float, default=0.)
    parser.add_argument('--pyramid_dim', type=int, default=128)
    parser.add_argument('--pyramid_heads', type=int, default=4)
    parser.add_argument('--pyramid_patch_len', type=int, choices=[24], default=24)
    parser.add_argument('--pyramid_expansion', type=int, default=2)
    parser.add_argument('--pyramid_dropout', type=float, default=.1)
    parser.add_argument('--random_seed', type=int, default=2024)
    parser.add_argument('--num_workers', type=int, choices=[0], default=0)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--learning_rate', type=float, default=.003)
    parser.add_argument('--lradj', default='type3')
    parser.add_argument('--pct_start', type=float, default=.3)
    parser.add_argument('--train_epochs', type=int, default=30)
    parser.add_argument('--patience', type=int, default=5)
    parser.add_argument('--use_amp', action='store_true')
    parser.add_argument('--use_gpu', type=parse_bool, default=True)
    parser.add_argument('--gpu', type=int, choices=[0], default=0)
    parser.add_argument('--output', default='./runs/')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--skip_test', action='store_true', help='Select the best model on validation and defer testing')
    parser.add_argument('--check_config', action='store_true', help=argparse.SUPPRESS)
    return parser


def parse_args(argv=None):
    probe=argparse.ArgumentParser(add_help=False)
    probe.add_argument('--config',default='configs/pmbi_hparams.py');probe.add_argument('--exp_key',default='PEMS04_96')
    selected,_=probe.parse_known_args(argv)
    parser=build_parser()
    if selected.config:
        path=(PROJECT_ROOT/selected.config).resolve()
        if not path.is_relative_to(PROJECT_ROOT) or not path.is_file(): parser.error('Config must be an existing project-local file')
        if not selected.exp_key: parser.error('--config requires --exp_key')
        spec=importlib.util.spec_from_file_location('pmbi_selected_config',path)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        try:
            dataset,horizon=selected.exp_key.rsplit('_',1)
            defaults=module.get_config(dataset,int(horizon))
        except (KeyError,ValueError) as exc: parser.error(str(exc))
        actions={action.dest:action for action in parser._actions}
        unknown=set(defaults)-set(actions)
        if unknown: parser.error('Unknown config parameters: '+str(sorted(unknown)))
        for key,value in defaults.items():
            action=actions[key]
            if action.choices is not None and value not in action.choices: parser.error('Invalid configured '+key)
            if isinstance(action,(argparse._StoreTrueAction,argparse._StoreFalseAction)) and not isinstance(value,bool): parser.error('Boolean required: '+key)
            if action.type is not None: defaults[key]=action.type(value)
            action.required=False
        parser.set_defaults(**defaults)
    elif selected.exp_key: parser.error('--exp_key requires --config')
    args=parser.parse_args(argv)
    for name in ('root_path', 'output', 'config'):
        value=getattr(args,name,'')
        if value:
            path=(PROJECT_ROOT/value).resolve()
            if not path.is_relative_to(PROJECT_ROOT): parser.error('Cross-project path prohibited: '+name)
            setattr(args,name,path.relative_to(PROJECT_ROOT).as_posix())
    return args

def main(argv=None):
    os.chdir(PROJECT_ROOT)
    args=parse_args(argv)
    if args.check_config:
        import json
        print(json.dumps(vars(args),indent=2));return
    random.seed(args.random_seed);torch.manual_seed(args.random_seed);np.random.seed(args.random_seed)
    args.use_gpu=bool(torch.cuda.is_available() and args.use_gpu)
    print('Args in experiment:');print(args)
    from exp.exp_pmbi import run_experiment
    run_experiment(args)

if __name__=='__main__': main()
