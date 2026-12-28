# CholecTrack20 Benchmark: YOLO11, EfficientDet-D0, and EA-StrongSORT

This repository is a reproducible benchmark of surgical tool detection and multi-object tracking on CholecTrack20. It compares YOLO11 and EfficientDet-D0 as detector baselines, then uses the stronger detector output with EA-StrongSORT for tracking evaluation.

The project is organized for public sharing as a clean benchmark reference:

- source code, configs, and small benchmark summaries are tracked in Git
- datasets, checkpoints, generated logs, and large exports stay out of version control
- results are presented as a benchmark comparison, not as a dataset contribution
- the reported numbers were produced under the compute, time, and parameter-sweep limits available during the project

## Highlights

- Two detector baselines: YOLO11 and EfficientDet-D0
- CholecTrack20-specific detector evaluation with per-class and challenge metrics
- StrongSORT tracking benchmark across visibility, intracorporeal, and intraoperative perspectives
- Compact result tables stored under `benchmarks/` for easy citation and review

## Skills Demonstrated

- PyTorch-based model training and evaluation
- Ultralytics YOLO integration and detector benchmarking
- EfficientDet implementation and COCO-style metric reporting
- Multi-object tracking with StrongSORT and MOT evaluation
- Experiment management, result logging, and reproducible workflow design
- Clear technical documentation for public-facing portfolio use

## Evaluation workflow

The benchmark evaluates detector training, detection quality, inference speed, and multi-object tracking across multiple perspectives. The original run summaries, configuration comparisons, and per-video evaluation artifacts remain in `benchmarks/`.

## Scope And Limitations

This benchmark should be read as a careful, real-world project result rather than a perfectly exhaustive study.

- Training time was bounded by the available project schedule.
- Model search was limited to the detector families and parameter ranges that were practical to run end-to-end.
- The reported results are therefore the strongest benchmark numbers reached within those constraints, not an unconstrained global optimum.
- The code and recorded evaluation artifacts provide a reproducible basis for inspecting the detector and tracking workflow.

## Repository Layout

```text
DeepLearningProject/
|-- benchmarks/
|-- configs/
|-- src/
|-- dataset/        # local only, ignored by Git
|-- results/        # local outputs, ignored by Git
`-- runs/           # local detector/tracking outputs, ignored by Git
```

## Setup

This project assumes a Conda-based Python environment.

```powershell
conda env create -f environment.yml
conda activate deep_learning_project
python -m src.train check-env
```

Recommended smoke checks:

```powershell
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
python -m pip check
python -c "import cv2, boxmot, pycocotools, motmetrics; print('tracking deps ok')"
```

## Data Preparation

Place the CholecTrack20 dataset and annotations under:

```text
dataset/cholecTrack20/
dataset/annotations/
```

Prepare the YOLO-style labels used by the detector pipeline:

```powershell
python -m src.train prepare-data --source dataset/cholecTrack20 --out dataset/yolo_cholecTrack20
python -m src.train validate-data --data dataset/yolo_cholecTrack20/cholecTrack20.yaml
```

## Running The Benchmark

EfficientDet-D0 detector training and evaluation:

```powershell
python -m src.train train-detector --config configs/efficientdet_cholecTrack20.yaml --preset final --epochs 300 --patience 30 --device 0 --name final_efficientdet_d0
python -m src.train evaluate-detector --weights results/weights/efficientdet_best.pth --split val
python -m src.train cholec-detection-eval --weights results/weights/efficientdet_best.pth --split val --half
```

YOLO11 baseline training and evaluation:

```powershell
python -m src.train train-detector --config configs/yolov11_cholecTrack20.yaml --detector-backend yolo --preset final --device 0 --name final_yolo11
python -m src.train evaluate-detector --weights results/weights/best.pt --split val
python -m src.train cholec-detection-eval --weights results/weights/best.pt --split val --model-name YOLO11
```

Tracking benchmark and MOT evaluation:

```powershell
python -m src.train benchmark-trackers --weights results/weights/efficientdet_best.pth --source dataset/cholecTrack20/Testing --trackers strongsort --perspectives visibility intracorporeal intraoperative --device 0
python -m src.train evaluate-tracking --trackers strongsort --perspectives visibility intracorporeal intraoperative --iou-threshold 0.5
```

## Benchmark Files

The tracked benchmark summaries live under `benchmarks/`:

- `benchmarks/detection/efficientdet_detection_results.csv`
- `benchmarks/detection/efficientdet_hyperparameter_comparison.csv`
- `benchmarks/detection/yolo11_detection_results.md`
- `benchmarks/detection/yolo11_hyperparameter_comparison.md`
- `benchmarks/tracking/strongsort_tracking_results.csv`
- `benchmarks/tracking/strongsort_tracking_evaluation.csv`
- `benchmarks/tracking/strongsort_tracking_evaluation_class_agnostic.csv`
- `benchmarks/tracking/strongsort_tracking_per_video.csv`
- `benchmarks/notes/EA_STRONGSORT_TRACKING_RESULTS.md`
- `benchmarks/notes/EA_STRONGSORT_TRACKING_EVALUATION.md`
- `benchmarks/notes/EA_STRONGSORT_TRACKING_EVALUATION_CLASS_AGNOSTIC.md`
- `benchmarks/notes/EFFICIENTDET_HYPERPARAMETER_COMPARISON.md`
- `benchmarks/summary/project_experiment_summary_for_drs.md`
- `benchmarks/summary/project_experiment_summary_for_drs.csv`

## Reproducibility Notes

- This repository does not include the dataset, checkpoints, or generated reports.
- Benchmark numbers here are local experiment results and should be described as such in CVs, papers, or portfolios.
- The CholecTrack20 benchmark files are intentionally small so the repo stays readable and shareable.

## Citation

If you reference this repository in a paper, report, portfolio, or GitHub README, use the included `CITATION.cff` file or cite the project title directly:

> CholecTrack20 Benchmark: YOLO11, EfficientDet-D0, and EA-StrongSORT

## References

- CholecTrack20 benchmark: https://github.com/CAMMA-public/cholectrack20
- StrongSORT: https://github.com/dyhBUPT/StrongSORT
- EfficientDet PyTorch: https://github.com/rwightman/efficientdet-pytorch
