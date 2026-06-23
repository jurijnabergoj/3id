from pathlib import Path
import torch
import timm

filename = Path("../../weights/efficientnet_b0_weights_best_acc.tar")
checkpoint = torch.load(filename, map_location=torch.device("cpu"))

model = timm.create_model("efficientnet_b0", pretrained=True, num_classes=1081)
model.load_state_dict(checkpoint["model"])

torch.save(model.state_dict(), "../../weights/efficientnet_b0_model.pt")
