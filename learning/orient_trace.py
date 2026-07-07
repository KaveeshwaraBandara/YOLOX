import torch
from yolox.exp import get_exp

exp = get_exp(exp_name="yolox-s"); exp.num_classes = 20
model = exp.get_model().eval()

csp  = model.backbone.backbone   # CSPDarknet
head = model.head

print("="*58, "\n  PART A: image -> backbone stages (space folds into channels)\n" + "="*58)

logs = []
# Focus: hook its inner conv, read INPUT = the 12-ch sliced tensor (pre-conv)
def focus_pre(mod, inp, out):
    logs.append(("Focus SLICE (pre-conv)", tuple(inp[0].shape)))
    logs.append(("Focus after conv     ", tuple(out.shape)))
csp.stem.conv.register_forward_hook(focus_pre)
for name in ["dark2","dark3","dark4","dark5"]:
    getattr(csp, name).register_forward_hook(
        (lambda n: lambda m,i,o: logs.append((f"{n}", tuple(o.shape))))(name))

x = torch.zeros(1,3,640,640)
with torch.no_grad():
    _ = model(x)
for t,s in logs: print(f"  {t:22s} {s}")

print("\n" + "="*58, "\n  PART B: ONE neck level through the head (permute->reshape)\n" + "="*58)
# Re-run just the head's per-level ops on P3 (stride 8, 80x80) by hand,
# mirroring yolo_head.forward for a single level.
feats = model.backbone(x)                      # (P3,P4,P5)
P3 = feats[0]
print(f"  neck P3 in            {tuple(P3.shape)}")
with torch.no_grad():
    s   = head.stems[0](P3)
    cf  = head.cls_convs[0](s); co = head.cls_preds[0](cf)   # (1,20,80,80)
    rf  = head.reg_convs[0](s); ro = head.reg_preds[0](rf)   # (1, 4,80,80)
    oo  = head.obj_preds[0](rf)                              # (1, 1,80,80)
    out = torch.cat([ro, oo, co], 1)                         # (1,25,80,80)
    print(f"  reg/obj/cls concat    {tuple(out.shape)}   <- 4+1+20 = 25, still 2-D grid")
    b,c,h,w = out.shape
    out_p = out.permute(0,2,3,1)                             # channels-last
    print(f"  after PERMUTE         {tuple(out_p.shape)}   <- 25 moved to last axis")
    out_r = out_p.reshape(b, h*w, c)                         # collapse grid
    print(f"  after RESHAPE         {tuple(out_r.shape)}   <- 80x80 grid IS now 6400")
print("  (P4->1600, P5->400; cat(dim=1) -> 6400+1600+400 = 8400)")
