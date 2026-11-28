# WaveTrack: Wave-inspired Dynamic Coupling for RGBT Tracking

Implementation of the paper [WaveTrack: Wave-inspired Dynamic Coupling for RGBT Tracking]

## Environment Installation
```
conda env create -f environment.yml
conda activate wavetrack
```

## Project Paths Setup
Run the following command to set paths for this project
```
python tracking/create_default_local_file.py --workspace_dir . --data_dir ./data --save_dir ./output
```
After running this command, you can also modify paths by editing these two files
```
lib/train/admin/local.py  # paths about training
lib/test/evaluation/local.py  # paths about testing
```

## Data Preparation
Download the following datasets and place them under ./data/:
- [GTOT, RGBT210, RGBT234, LasHeR](https://chenglongli.cn/Datasets-and-benchmark-code/)
```
${PROJECT_ROOT}
  -- data
      -- GTOT
          |-- BlackCar
          |-- Black5wan1
          ...
      -- RGBT210
          |-- afterrain
          |-- aftertree
          ...
      -- RGBT234
          |-- afterrain
          |-- aftertree
          ...
      -- LasHeR
          |-- train
          |-- test
          ...
      
```

## Training
Download the pretrained [foundation model](https://pan.baidu.com/s/15GjTLQboXcfJaTD5sLLRDQ?pwd=hmaa) and put it under ./pretrained/.
```
bash train.sh
```
You can train models with various variants by modifying ```train.sh```.

## Evaluation
Modify the `<DATASET_PATH>` and `<SAVE_PATH>` in `./RGBT_workspace/test_rgbt_mgpus.py`, then run:

```
bash test.sh
```
### Evaluation Tools
- GTOT/RGBT210/RGBT234/LasHeR: Use the [Evaluation Toolkit](https://chenglongli.cn/Datasets-and-benchmark-code/)

### Results on LasHeR Testing Set

| Model | Backbone | Pretraining | Precision | NormPrec | Success | Checkpoint |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| WaveTrack | ViT-Base | DropMAE | 78.0 | 73.3 | 61.8 | [Baidu Disk](https://pan.baidu.com/s/1VT70g7BgVV-LrV6gNnJj2w), code: sskw |


## Acknowledgments
Our project is developed upon [OSTrack](https://github.com/botaoye/OSTrack). Thanks for their contributions which help us to quickly implement our ideas.
