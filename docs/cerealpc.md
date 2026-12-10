# PlantEye and cerealpc

pclabel was first written for the Cereal Derby PlantEye F600 scans of the cerealpc project.
The `planteye` reader reads those group folders directly:

```text
data/Group01_block1360/Group01_2026-09-15.zip
    Group01_2026-09-15/1360_20260915T012356_pot57.ply
    Group01_2026-09-15/pots.csv
```

The scan id is `block<block>_pot<pot>_<date>`, the same as the label files written since the
first labelled pot. Species come from `pots.csv`.

## The cerealpc command

In cerealpc, `scripts/label_tool.py` starts pclabel with two cerealpc plug-ins:

| Plug-in | What it does |
|---|---|
| `cerealpc.pclabel_plugins:segmodel` | pre-labels with a cerealpc `SegModel` (`--model`) |
| `cerealpc.pclabel_plugins:autonumber` | proposes plant and culm numbers (`u`) |

From the cerealpc folder, in PowerShell:

```powershell
$env:PYTHONPATH = "src;scripts"
.venv\Scripts\python.exe scripts\label_tool.py data\Group01_block1360 2026-09-29 35 --species Wheat
```

Labels go to `labels\` as before. The default model is
`outputs\learnseg\models\geometry.joblib`. Trained models are not distributed with cerealpc or pclabel:
train your own with cerealpc's `scripts/train_seg.py` or `scripts/finetune_nn.py` (see the cerealpc README),
which write the model files. To use another model:

```powershell
.venv\Scripts\python.exe scripts\label_tool.py data\Group01_block1360 2026-09-29 35 --species Wheat `
    --model outputs\finetune\final_trees_ft.joblib
```

Pots that already have labels keep them. New pots are pre-labelled with the new model, and the
log of each new pot records the model.

## The same with the pclabel command

```powershell
pclabel data\Group01_block1360 2026-09-29 35 --species Wheat --labels-dir labels `
    --prelabel cerealpc.pclabel_plugins:segmodel --model outputs\learnseg\models\geometry.joblib `
    --proposer cerealpc.pclabel_plugins:autonumber --legacy-cache
```
