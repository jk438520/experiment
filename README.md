# Visual Quality Asessment Experiments

This repo is WIP. I suggest running on A100 on enthropy.

## Required Data structure

```
dxomark/
├── images/
│   ├── 0a82caff8e85.jpg
│   └── ...
└── ...
```

## Pipeline shortened

- Insert Youlias dxomark dataset into the repo.
- Run `python build_finetune_dataset.py` to prepare the dataset for finetuning. This should create downscales and crops and save them in `dataset/overviews/` and `dataset/tiles/`.
- Run `sbatch finetune_vlm.sbatch` to finetune the model.
- Run `python prepare_validation_dataset.py` to prepare the validation dataset.
- Run `sbatch validate_vlm.sbatch` to validate the model.

## Pipeline full

- Insert Youlias dxomark dataset into the repo.
- Run `sbatch prepare_dataset.sbatch` to prepare the dataset. This should pair images into pairs and create comparative descriptions.
- Run `python build_finetune_dataset.py` to prepare the dataset for finetuning. This should create downscales and crops and save them in `dataset/overviews/` and `dataset/tiles/`.
- Run `sbatch finetune_vlm.sbatch` to finetune the model.
- Run `python prepare_validation_dataset.py` to prepare the validation dataset.
- Run `sbatch validate_vlm.sbatch` to validate the model.

## Viewing results

Most scripts generate html artifacts. You can run `python browse.py` to view them.