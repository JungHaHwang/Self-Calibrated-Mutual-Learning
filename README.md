# Unified SML / CODIS / KDCL Training Code (Simple Layout)

This repository provides a **single-file--based unified training
framework** for SML, CODIS, and KDCL.

## File Structure

-   `models.py` : MobileNetV3-Large, MobileOne-S0, ResNet-18\
-   `datasets.py` : CUB-200-2011, Flowers-102, Oxford-IIIT Pets\
-   `losses.py` : CE, OLS, DML, SML, CODIS, KDCL (training loop
    included)\
-   `utils.py` : device setup / seed initialization / evaluation\
-   `main.py` : CLI entry point

## Usage

``` bash
cd sml_codis_kdcl_simple

# Examples
python main.py --model mobilenetv3 --dataset pets --loss ce
python main.py --model mobilenetv3 --dataset flowers102 --loss sml
python main.py --model mobileone_s0 --dataset cub200 --loss kdcl
```

## Arguments

-   `--model` : `mobilenetv3`, `mobileone_s0`, `resnet18`\
-   `--dataset` : `cub200`, `flowers102`, `pets`\
-   `--loss` : `ce`, `dml`, `ols`, `sml`, `codis`, `kdcl`

## Training Details

All training strategies use the **CosineAnnealingLR** scheduler.

-   **CE / OLS** : saves **1 model**
-   **DML / SML** : saves **2 models**
-   **CODIS / KDCL** : saves **3 models**

**CUB-200-2011** dataset is not downloaded automatically.
Please download it separately and specify the dataset path manually before training.
