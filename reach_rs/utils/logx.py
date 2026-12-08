import csv
import json
import math
import os
import os.path as osp
import time
from types import SimpleNamespace
from typing import Any, Dict, Mapping, Optional
import numpy as np
DEFAULT_LOG_DIR = 'outputs/logs'

def convert_json(obj: Any) -> Any:
    if isinstance(obj, SimpleNamespace):
        return convert_json(vars(obj))
    if isinstance(obj, Mapping):
        return {str(k): convert_json(v) for (k, v) in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [convert_json(v) for v in obj]
    if isinstance(obj, set):
        return sorted((convert_json(v) for v in obj))
    if isinstance(obj, np.ndarray):
        return convert_json(obj.tolist())
    if isinstance(obj, np.generic):
        return convert_json(obj.item())
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else str(obj)
    if isinstance(obj, (str, int, bool)) or obj is None:
        return obj
    if hasattr(obj, 'detach') and hasattr(obj, 'cpu'):
        return convert_json(obj.detach().cpu().numpy())
    return str(obj)

def _csv_value(obj: Any) -> Any:
    value = convert_json(obj)
    if isinstance(value, (dict, list)):
        return json.dumps(value, sort_keys=True)
    return value

def setup_logger_kwargs(exp_name: str, seed: Optional[int]=None, algo: Optional[str]=None, data_dir: Optional[str]=None, datestamp: bool=False) -> Dict[str, str]:
    data_dir = data_dir or DEFAULT_LOG_DIR
    relpath = exp_name
    if seed is not None:
        algo_name = algo or osp.basename(exp_name)
        if datestamp:
            stamp = time.strftime('%Y-%m-%d_%H-%M-%S')
            subfolder = f'{algo_name}-{stamp}_s{seed}'
        else:
            subfolder = f'{algo_name}_s{seed}'
        relpath = osp.join(relpath, subfolder)
    return {'output_dir': osp.join(data_dir, relpath), 'exp_name': exp_name}

def create_experiment_logger(args: Any, config: Any, save_path: Optional[str]=None, data_dir: Optional[str]=None, datestamp: bool=False, extra_config: Optional[Mapping[str, Any]]=None):
    env_cfg = getattr(config, 'env', None)
    env_name = getattr(args, 'env_name', None) or getattr(env_cfg, 'name', None) or 'default'
    algo = getattr(args, 'repr_type', None) or getattr(args, 'algo_name', None) or getattr(args, 'exp_name', None) or 'algorithm'
    exp_name = getattr(args, 'exp_name', None) or algo
    lagrg_cfg = getattr(config, 'Lagrangian', None)
    threshold = getattr(lagrg_cfg, 'constraint_threshold', None)
    phi_penalty = getattr(args, 'phi_penalty', None)
    exp_parts = [str(exp_name)]
    if threshold is not None and f'c{threshold}' not in str(exp_name):
        exp_parts.append(f'c{threshold}')
    if phi_penalty is not None and f'p{phi_penalty}' not in str(exp_name):
        exp_parts.append(f'p{phi_penalty}')
    log_exp_name = osp.join(str(env_name), '_'.join(exp_parts))
    logger_kwargs = setup_logger_kwargs(exp_name=log_exp_name, seed=getattr(args, 'seed', None), algo=str(algo), data_dir=data_dir or DEFAULT_LOG_DIR, datestamp=datestamp)
    logger = Logger(**logger_kwargs)
    config_payload = {'args': vars(args), 'config': config, 'logger': {'output_dir': logger.output_dir, 'experiment_name': log_exp_name, 'env_name': env_name}, 'save_path': save_path}
    if extra_config is not None:
        config_payload['extra'] = extra_config
    logger.save_config(config_payload)
    return logger

class Logger:

    def __init__(self, output_dir=None, exp_name=None):
        self.output_dir = output_dir or osp.join('/tmp/experiments', str(int(time.time())))
        self.exp_name = exp_name
        self._csv_headers = {}
        self._csv_rows = {}
        if osp.exists(self.output_dir):
            print(f'Warning: Log dir {self.output_dir} already exists! Storing info there anyway.')
        else:
            os.makedirs(self.output_dir, exist_ok=True)
        print(f'Logging data to {self.output_dir}')

    def save_config(self, config):
        config_json = convert_json(config)
        if self.exp_name is not None and isinstance(config_json, dict):
            config_json['exp_name'] = self.exp_name
        output = json.dumps(config_json, indent=4, sort_keys=True)
        print('Saving config:')
        print(output)
        with open(osp.join(self.output_dir, 'config.json'), 'w') as out:
            out.write(output)

    def log_metrics(self, metrics, step=None, file_name='progress'):
        if metrics is None:
            return
        stem = file_name[:-4] if file_name.endswith('.csv') else file_name
        row = {}
        if step is not None:
            row['step'] = _csv_value(step)
        for (key, value) in metrics.items():
            row[str(key)] = _csv_value(value)
        headers = self._csv_headers.setdefault(stem, [])
        for key in row:
            if key not in headers:
                headers.append(key)
        self._csv_rows.setdefault(stem, []).append(row)
        self._write_csv(stem)

    def _write_csv(self, stem):
        path = osp.join(self.output_dir, f'{stem}.csv')
        headers = self._csv_headers[stem]
        rows = self._csv_rows[stem]
        with open(path, 'w', newline='') as out:
            writer = csv.DictWriter(out, fieldnames=headers)
            writer.writeheader()
            writer.writerows(rows)
