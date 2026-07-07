# LEARNING_GUIDE.md — Orientation

## Goal of this session
Build a *trusted* shape trace, end-to-end, that every per-file dive validates against.
Probes (forward hooks) = logic analyzer on the board before reading the schematic.

## Environment
- Editable install: `python setup.py develop --no-deps` (the `pip install -e .` PEP517
  failure is ONLY the COCO-eval C++ op; irrelevant to a forward pass).
- `import yolox` works from any cwd after `develop`.

## Module tree (naming trap)
```
YOLOX
├── backbone   = YOLOPAFPN (the NECK)
│   └── backbone = CSPDarknet (the real backbone)
└── head
```
`model.backbone` is the neck; `model.backbone.backbone` is CSPDarknet.

## Ground-truth shape card (640 input, VOC 20-class)
```
input            (1,   3, 640, 640)
Focus SLICE      (1,  12, 320, 320)   space->depth: C×4, H/2, W/2 (no pixel discarded)
stem (post-conv) (1,  32, 320, 320)   conv projects 12 -> base(32)
dark2            (1,  64, 160, 160)
dark3 = C3       (1, 128,  80,  80)   stride 8
dark4 = C4       (1, 256,  40,  40)   stride 16
dark5 = C5       (1, 512,  20,  20)   stride 32
PAFPN P3/P4/P5   128 / 256 / 512      widths PRESERVED per level (NOT equalized to one width)
head/level       (1,25,H,W) --permute--> (1,H,W,25) --reshape--> (1,H*W,25)
concat(dim=1)    6400 + 1600 + 400 = 8400
FINAL            (1, 8400, 25)        25 = 4(box) + 1(obj) + 20(cls)
```

## Key corrections captured this session
- **Neck does NOT equalize channel widths.** YOLOX PAFPN preserves each level's width
  (128/256/512). (RetinaNet-style FPN equalizes to 256; YOLOX does not.) Verified by probe.
- **`25`/class probs are born in the HEAD**, via 1x1 preds convs — never at the neck.
  Neck output is generic (1,C,H,W) features.
- **permute BEFORE reshape** is the correctness-critical order. Skipping permute yields the
  SAME (1,H*W,25) shape but silently corrupts row ordering. Watched shape-by-shape in Part B.
- **eval vs train fork:** eval() -> decoded (1,8400,25) ready for NMS; train() -> loss + raw
  per-level grids. The `if self.training:` branch in head/yolox is the switch.

## Per-file dive order (spin one chat each)
network_blocks -> darknet -> yolo_pafpn -> yolo_head -> yolox -> Exp config

## Scripts
- orient_hooks.py  : module-boundary hooks (backbone / neck / head)
- orient_trace.py  : fine-grained Focus + stages + one level through permute/reshape
