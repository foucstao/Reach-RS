import torch

class DeviceConfig:
    DEVICE = torch.device('cpu')

    def __init__(self):
        pass

    def select_device(self, cudaid=-1):
        if cudaid >= 0 and torch.cuda.is_available():
            DeviceConfig.DEVICE = torch.device('cuda:%d' % cudaid)
        else:
            DeviceConfig.DEVICE = torch.device('cpu')
