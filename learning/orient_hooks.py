import torch
from yolox.exp import get_exp

exp = get_exp(exp_name="yolox-s"); exp.num_classes = 20
model = exp.get_model().eval()

cspdarknet = model.backbone.backbone   # inner CSPDarknet
pafpn      = model.backbone            # neck
head       = model.head

logs = []
def mk(tag):
    def hook(mod, inp, out):
        if isinstance(out, dict):                      # CSPDarknet returns {name: feat}
            for k, v in out.items():
                logs.append((f"{tag}[{k}]", tuple(v.shape)))
        elif isinstance(out, (tuple, list)):           # PAFPN returns (P3,P4,P5)
            for i, v in enumerate(out):
                logs.append((f"{tag}[{i}]", tuple(v.shape)))
        else:
            logs.append((tag, tuple(out.shape)))
    return hook

h1 = cspdarknet.register_forward_hook(mk("BACKBONE CSPDarknet"))
h2 = pafpn.register_forward_hook(mk("NECK  PAFPN"))
h3 = head.register_forward_hook(mk("HEAD"))

x = torch.zeros(1, 3, 640, 640)
with torch.no_grad():
    out = model(x)

for tag, shp in logs:
    print(f"{tag:28s} {shp}")
print(f"{'FINAL model output':28s} {tuple(out.shape)}")

for h in (h1, h2, h3): h.remove()
