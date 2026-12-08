from typing import Union
import types
import numpy as np
import torch
from reach_rs.utils.config import DeviceConfig

def to_tensor(x: Union[torch.Tensor, np.ndarray]) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        if x.device != DeviceConfig.DEVICE:
            return x.to(device=DeviceConfig.DEVICE)
        else:
            return x
    x = torch.as_tensor(x, device=DeviceConfig.DEVICE, dtype=torch.float32)
    return x

def to_numpy(x: Union[torch.Tensor, np.ndarray]) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        x = x.detach().cpu().numpy()
    return x

def assert_finite(name, value):
    if isinstance(value, torch.Tensor):
        if torch.isfinite(value).all():
            return
        value_detached = value.detach()
        bad_mask = ~torch.isfinite(value_detached)
        bad_index = bad_mask.nonzero(as_tuple=False)[0].tolist()
        bad_value = value_detached[tuple(bad_index)].item()
        finite_values = value_detached[torch.isfinite(value_detached)]
        if finite_values.numel() > 0:
            finite_min = finite_values.min().item()
            finite_max = finite_values.max().item()
        else:
            finite_min = finite_max = None
        raise FloatingPointError(f'{name} contains non-finite values: shape={tuple(value.shape)}, dtype={value.dtype}, first_bad_index={bad_index}, first_bad_value={bad_value}, finite_min={finite_min}, finite_max={finite_max}')
    array = np.asarray(value)
    if np.isfinite(array).all():
        return
    bad_mask = ~np.isfinite(array)
    bad_index = np.argwhere(bad_mask)[0].tolist()
    bad_value = array[tuple(bad_index)]
    finite_values = array[np.isfinite(array)]
    finite_min = finite_values.min() if finite_values.size > 0 else None
    finite_max = finite_values.max() if finite_values.size > 0 else None
    raise FloatingPointError(f'{name} contains non-finite values: shape={array.shape}, dtype={array.dtype}, first_bad_index={bad_index}, first_bad_value={bad_value}, finite_min={finite_min}, finite_max={finite_max}')

def assert_module_finite(name, module, check_grad: bool=False):
    for (param_name, param) in module.named_parameters():
        assert_finite(f'{name}.{param_name}', param.data)
        if check_grad and param.grad is not None:
            assert_finite(f'{name}.{param_name}.grad', param.grad)

def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def soft_update(model_old, model_new, tau):
    for (o, n) in zip(model_old.parameters(), model_new.parameters()):
        o.data.copy_(o.data * (1 - tau) + n.data * tau)

def recusive_update(cfg: object, cfg_dict: dict):
    for (k, v) in cfg_dict.items():
        if isinstance(v, dict):
            setattr(cfg, k, types.SimpleNamespace())
            recusive_update(getattr(cfg, k), v)
        else:
            setattr(cfg, k, v)

def dict2attr(cfg_dict):
    config = types.SimpleNamespace()
    recusive_update(config, cfg_dict)
    return config
