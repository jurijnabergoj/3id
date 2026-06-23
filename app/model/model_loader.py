import timm
import torch


def load_model(weights_path: str):
    model = timm.create_model("efficientnet_b0", pretrained=True, num_classes=1081)
    state_dict = torch.load(weights_path, map_location="cpu")

    model.load_state_dict(state_dict)
    return model
