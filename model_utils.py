import torch
import net
from torchvision import transforms
import numpy as np
def get_adaface_model(weights_path, architecture):
    model_name =architecture
    model = net.build_model(model_name=model_name)
    ckpt = torch.load(weights_path, map_location=torch.device('cpu'))
    model.load_state_dict({key.replace('model.', ''):val
                for key,val in ckpt['state_dict'].items() if 'model.' in key})
    model = model.eval()
    device = "cpu"
    if torch.cuda.is_available():
        model = model.cuda()
        device = "cuda"
    return model, device

def get_model(weight_path, architecture):
    ada_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Resize((112,112), antialias=True),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
        ])
    
    if architecture.split("_")[0] == "adaface":
        model, device = get_adaface_model(weight_path, "_".join(architecture.split("_")[1:]))
        model.eval()

        return lambda x: model(x)[0] , device , ada_transform
    else:
        raise NotImplementedError(f"Architecture {architecture} not implemented")