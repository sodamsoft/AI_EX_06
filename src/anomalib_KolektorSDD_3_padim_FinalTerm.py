from pathlib import Path
from copy import deepcopy

import torch
import pandas as pd

from sklearn.model_selection import train_test_split

from lightning.pytorch import seed_everything

from anomalib.data import Kolektor
from anomalib.engine import Engine
from anomalib.models import Patchcore
from anomalib.visualization import visualize_image_item

from IPython.display import display

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
)

from anomalib.models import Padim

import cv2
import shutil


from anomalib.pre_processing import PreProcessor

from torchvision.transforms.v2 import (
    Compose,
    GaussianBlur,
    Resize,
    Normalize
)

from torchvision.transforms import InterpolationMode

# ============================================================
# 1. 경로 및 환경 설정
# ============================================================

DATA = Path('O:/anomalib_lab/datasets')
RESULTS = Path('O:/anomalib_lab/results/patchcore_usage')

DATA.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(parents=True, exist_ok=True)

seed_everything(42)


class NotebookEngine(Engine):

    def _setup_workspace(self, *args, **kwargs):
        kwargs['versioned_dir'] = False
        return super()._setup_workspace(*args, **kwargs)

# ============================================================
# Gaussian Denoising 전처리
# ============================================================

def apply_gaussian_denoising(
    source_dir,
    output_dir,
    kernel_size=(3, 3),
    sigma=0.5
):

    source_dir = Path(source_dir)
    output_dir = Path(output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)

    image_extensions = ['.jpg', '.jpeg', '.png']

    image_count = 0
    mask_count = 0

    for file_path in source_dir.rglob('*'):

        if not file_path.is_file():
            continue

        relative_path = file_path.relative_to(source_dir)
        output_path = output_dir / relative_path

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        # ------------------------------------------------
        # 원본 이미지에 Gaussian Blur 적용
        # ------------------------------------------------

        if file_path.suffix.lower() in image_extensions:

            image = cv2.imread(str(file_path))

            if image is None:
                raise ValueError(
                    f"이미지를 읽을 수 없습니다: {file_path}"
                )

            denoised_image = cv2.GaussianBlur(
                image,
                kernel_size,
                sigma
            )

            cv2.imwrite(
                str(output_path),
                denoised_image
            )

            image_count += 1

        # ------------------------------------------------
        # BMP Mask는 원본 그대로 복사
        # ------------------------------------------------

        else:

            shutil.copy2(
                file_path,
                output_path
            )

            if file_path.suffix.lower() == '.bmp':
                mask_count += 1

    print("\n========== Gaussian Denoising ==========")
    print(f"Kernel Size : {kernel_size}")
    print(f"Sigma       : {sigma}")
    print(f"Image Count : {image_count}")
    print(f"Mask Count  : {mask_count}")
    print(f"Output Path : {output_dir}")

    return output_dir

# ============================================================
# Gaussian Denoising 데이터셋 생성
# ============================================================

SOURCE_DATA = DATA / 'KolektorSDD'

GAUSSIAN_DATA = DATA / 'KolektorSDD_Gaussian'

GAUSSIAN_DATA = apply_gaussian_denoising(
    source_dir=SOURCE_DATA,
    output_dir=GAUSSIAN_DATA,
    kernel_size=(3, 3),
    sigma=0.3
)

# ============================================================
# 2. KolektorSDD 데이터 로딩
# ============================================================

kolektor_data = Kolektor(
    root=GAUSSIAN_DATA, # SOURCE_DATA, # DATA / 'KolektorSDD',

    train_batch_size=4,
    eval_batch_size=4,
    num_workers=0,

    test_split_mode='from_dir',

    # 검증 데이터는 아래에서 직접 분리
    val_split_mode='same_as_test',
    val_split_ratio=0.5,

    seed=42,
)

kolektor_data.setup()

# ============================================================
# 3. 데이터 분할
# ============================================================

# DataFrame 복사
train_samples = kolektor_data.train_data.samples.copy()
test_samples = kolektor_data.test_data.samples.copy()

print("전체 train 샘플 수:", len(kolektor_data.train_data.samples))
print("전체 test 샘플 수:", len(kolektor_data.test_data.samples))

# ------------------------------------------------------------
# 3-1. Training : 양품만 사용
# ------------------------------------------------------------

train_samples = train_samples[train_samples['label_index'] == 0].copy()

if len(train_samples) == 0:
    raise ValueError("Training 데이터에 양품 이미지가 없습니다.")

# 학습 데이터 적용
kolektor_data.train_data.samples = train_samples.reset_index(drop=True)

# ------------------------------------------------------------
# 3-2. Test 데이터에서 불량 이미지 분리
# ------------------------------------------------------------

defect_samples = test_samples[test_samples['label_index'] == 1].copy()
normal_samples = test_samples[test_samples['label_index'] == 0].copy()

print("kolektor test-defect 샘플 수:", len(defect_samples))
print("kolektor test-normal 샘플 수:", len(normal_samples))

if len(defect_samples) < 2:
    raise ValueError("Validation/Test 분리를 위한 불량 이미지가 부족합니다.")

# 불량 이미지 5:5 분리
val_defect_samples, test_defect_samples = train_test_split(
    defect_samples,
    test_size=0.5,
    random_state=42,
    shuffle=True,
)


# split = 0 : Val : 불량     , testing : 불량 + 정상
#       = 1 : Val : 불량+정상 , testing : 불량 + 정상
bDataSplit=0

if bDataSplit==0:
    # Test는 정상 + 나머지 불량 이미지
    test_samples = pd.concat(
        [normal_samples, test_defect_samples],
        axis=0
    ).sample(frac=1, random_state=42).reset_index(drop=True)

    val_samples = val_defect_samples.reset_index(drop=True)
else:
    print("AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA")
    # 정상 이미지 5:5 분리
    val_normal_samples, test_normal_samples = train_test_split(
        normal_samples,
        test_size=0.5,
        random_state=42,
        shuffle=True,
    )

    test_samples = (
        pd.concat([test_normal_samples, test_defect_samples], ignore_index=True)
        .sample(frac=1, random_state=42)
        .reset_index(drop=True)
    )

    val_samples = (
        pd.concat([val_normal_samples, val_defect_samples], ignore_index=True)
        .sample(frac=1, random_state=42)
        .reset_index(drop=True)
    )

# ------------------------------------------------------------
# 3-3. Validation 데이터셋 별도 구성
# ------------------------------------------------------------

if kolektor_data.val_data is None:
    raise RuntimeError("setup() 이후 Validation 데이터셋이 생성되지 않았습니다.")

# Test 데이터셋을 복사하여 Validation 데이터셋 생성
val_dataset = deepcopy(kolektor_data.val_data)
val_dataset.samples = val_samples.reset_index(drop=True)

# Datamodule에 적용
kolektor_data.val_data = val_dataset

kolektor_data.test_data.samples = test_samples.reset_index(drop=True)


# ============================================================
# 4. 데이터 분할 결과 확인
# ============================================================

split_result = pd.DataFrame({
    'Dataset': ['Training', 'Validation', 'Testing'],
    'Normal': [
        (kolektor_data.train_data.samples['label_index'] == 0).sum(),
        (kolektor_data.val_data.samples['label_index'] == 0).sum(),
        (kolektor_data.test_data.samples['label_index'] == 0).sum(),
    ],
    'Defect': [
        (kolektor_data.train_data.samples['label_index'] == 1).sum(),
        (kolektor_data.val_data.samples['label_index'] == 1).sum(),
        (kolektor_data.test_data.samples['label_index'] == 1).sum(),
    ],
})

display(split_result)


# 학습 데이터에 불량 이미지가 없는지 확인
assert (kolektor_data.train_data.samples['label_index'] == 1).sum() == 0

if bDataSplit==0:
    # Validation 데이터는 불량만 존재하는지 확인
    assert (kolektor_data.val_data.samples['label_index'] == 1).all()

print("데이터 분할 완료")


# ============================================================
# 4. 데이터 분할 결과 확인
# ============================================================

split_result = pd.DataFrame({
    'Dataset': ['Training', 'Validation', 'Testing'],
    'Normal': [
        (kolektor_data.train_data.samples['label_index'] == 0).sum(),
        (kolektor_data.val_data.samples['label_index'] == 0).sum(),
        (kolektor_data.test_data.samples['label_index'] == 0).sum(),
    ],
    'Defect': [
        (kolektor_data.train_data.samples['label_index'] == 1).sum(),
        (kolektor_data.val_data.samples['label_index'] == 1).sum(),
        (kolektor_data.test_data.samples['label_index'] == 1).sum(),
    ],
})

display(split_result)


# 학습 데이터에 불량 이미지가 없는지 확인
assert (kolektor_data.train_data.samples['label_index'] == 1).sum() == 0

if bDataSplit==0:
    # Validation 데이터는 불량만 존재하는지 확인
    assert (kolektor_data.val_data.samples['label_index'] == 1).all()

print("데이터 분할 완료")



# ============================================================
# 5. Padim 모델 생성
# ============================================================


# --------------------------------
# Gaussian Denoising + PaDiM

custom_transform = Compose([

    # 1. Gaussian Denoising
    GaussianBlur(
        kernel_size=3,
        sigma=0.5
    ),

    # 2. Resize
    Resize(
        size=(512, 256),
        interpolation=InterpolationMode.BILINEAR,
        antialias=True
    ),

    # 3. ImageNet Normalization
    Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )

])

custom_pre_processor = PreProcessor(
    transform=custom_transform
)




custom_model = Padim(
    backbone='resnet18',

    layers=['layer1', 'layer2', 'layer3'],
    n_features=100, #100

    # A. Denoising X
    pre_processor=Padim.configure_pre_processor(
        image_size=(512, 256)
    ),

    # B. Denoising O
    #pre_processor=custom_pre_processor,

    visualizer=False,
)

# ============================================================
# 6. Engine 생성
# ============================================================

custom_engine = NotebookEngine(
    default_root_dir=RESULTS / 'KolektorSDD'
)


# ============================================================
# 7. 모델 학습
# ============================================================

custom_engine.fit(
    model=custom_model,
    datamodule=kolektor_data,
)


# ============================================================
# 8. 시험 성능 평가
# ============================================================

custom_metrics = custom_engine.test(
    model=custom_model,
    datamodule=kolektor_data,
    verbose=False,
)

print("\nKolektorSDD 시험 성능")

display(
    pd.Series(
        custom_metrics[0],
        name='KolektorSDD 시험 성능'
    )
)

# ============================================================
# 8-1. Confusion Matrix
# ============================================================

y_true = []
y_pred = []

test_samples = kolektor_data.test_data.samples

for _, row in test_samples.iterrows():

    # 실제 정답 (0: Normal, 1: Defect)
    true_label = int(row['label_index'])

    # 이미지 예측
    prediction = custom_engine.predict(
        model=custom_model,
        data_path=row['image_path'],
        return_predictions=True,
    )[0]

    # 예측 정답
    pred_label = int(
        prediction.pred_label[0].cpu().item()
    )

    y_true.append(true_label)
    y_pred.append(pred_label)


# ------------------------------------------------------------
# Confusion Matrix 계산
# ------------------------------------------------------------

cm = confusion_matrix(
    y_true,
    y_pred,
    labels=[0, 1]
)

tn, fp, fn, tp = cm.ravel()


# ------------------------------------------------------------
# 성능 지표 출력
# ------------------------------------------------------------

print("\n========== Confusion Matrix ==========")

print(f"TN (Normal → Normal) : {tn}")
print(f"FP (Normal → Defect) : {fp}")
print(f"FN (Defect → Normal) : {fn}")
print(f"TP (Defect → Defect) : {tp}")

print("\n========== Classification Report ==========")

print(
    classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=['Normal', 'Defect'],
        digits=4,
        zero_division=0
    )
)


# ------------------------------------------------------------
# Confusion Matrix 시각화
# ------------------------------------------------------------

plt.figure(figsize=(7, 6))

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    cbar=False,
    xticklabels=['Normal', 'Defect'],
    yticklabels=['Normal', 'Defect'],
    annot_kws={'size': 16}
)

plt.title('KolektorSDD - Confusion Matrix', fontsize=14)
plt.xlabel('Predicted Label', fontsize=12)
plt.ylabel('True Label', fontsize=12)

plt.tight_layout()
plt.show()



'''
# ============================================================
# 8-1. Confusion Matrix + AUC-ROC
# ============================================================

y_true = []
y_pred = []
y_scores = []

test_samples = kolektor_data.test_data.samples

for _, row in test_samples.iterrows():

    # 실제 정답 (0: Normal, 1: Defect)
    true_label = int(row['label_index'])

    # 이미지 예측
    prediction = custom_engine.predict(
        model=custom_model,
        data_path=row['image_path'],
        return_predictions=True,
    )[0]

    # 예측 정답
    pred_label = int(
        prediction.pred_label[0].cpu().item()
    )

    # 이상 점수 (AUC-ROC 계산에 사용)
    anomaly_score = float(
        prediction.pred_score[0].cpu().item()
    )

    y_true.append(true_label)
    y_pred.append(pred_label)
    y_scores.append(anomaly_score)


# ------------------------------------------------------------
# Confusion Matrix 계산
# ------------------------------------------------------------

cm = confusion_matrix(
    y_true,
    y_pred,
    labels=[0, 1]
)

tn, fp, fn, tp = cm.ravel()


# ------------------------------------------------------------
# AUC-ROC 계산
# ------------------------------------------------------------

if len(set(y_true)) < 2:
    raise ValueError(
        "AUC-ROC 계산을 위해 Test 데이터에 정상과 불량이 모두 필요합니다."
    )

test_auc = roc_auc_score(
    y_true,
    y_scores
)


# ------------------------------------------------------------
# 성능 지표 출력
# ------------------------------------------------------------

print("\n========== Confusion Matrix ==========")

print(f"TN (Normal → Normal) : {tn}")
print(f"FP (Normal → Defect) : {fp}")
print(f"FN (Defect → Normal) : {fn}")
print(f"TP (Defect → Defect) : {tp}")

print("\n========== Classification Report ==========")

print(
    classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=['Normal', 'Defect'],
        digits=4,
        zero_division=0
    )
)

print("\n========== AUC-ROC ==========")
print(f"Test AUC-ROC : {test_auc:.4f}")


# ------------------------------------------------------------
# Confusion Matrix 시각화
# ------------------------------------------------------------

plt.figure(figsize=(7, 6))

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    cbar=False,
    xticklabels=['Normal', 'Defect'],
    yticklabels=['Normal', 'Defect'],
    annot_kws={'size': 16}
)

plt.title('KolektorSDD - Confusion Matrix', fontsize=14)
plt.xlabel('Predicted Label', fontsize=12)
plt.ylabel('True Label', fontsize=12)

plt.tight_layout()
plt.show()


# ------------------------------------------------------------
# ROC Curve 시각화
# ------------------------------------------------------------

fpr, tpr, roc_thresholds = roc_curve(
    y_true,
    y_scores,
    pos_label=1
)

plt.figure(figsize=(7, 6))

plt.plot(
    fpr,
    tpr,
    label=f'PaDiM (AUC = {test_auc:.4f})',
    linewidth=2
)

plt.plot(
    [0, 1],
    [0, 1],
    linestyle='--',
    label='Random Classifier'
)

plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')

plt.title('KolektorSDD - ROC Curve')

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()'''




# ============================================================
# 9. 불량 이미지 예측
# ============================================================

test_dataset = kolektor_data.test_data

test_samples = test_dataset.samples

custom_image_path = (
    test_samples[
        test_samples['label_index'] == 1
    ]
    .iloc[0]
    .image_path
)

print("\n선택된 이미지:", custom_image_path)


custom_prediction = custom_engine.predict(
    model=custom_model,
    data_path=custom_image_path,
    return_predictions=True,
)[0]


# ============================================================
# 10. 예측 결과 출력
# ============================================================

print("\n이상 탐지 결과")

print(
    '이상 점수:',
    float(custom_prediction.pred_score[0].cpu())
)

print(
    '이상 판정:',
    bool(custom_prediction.pred_label[0].cpu())
)


# ============================================================
# 11. 이상 탐지 결과 시각화
# ============================================================

custom_visualization = visualize_image_item(
    custom_prediction.items[0],

    fields=[
        'image',
        'anomaly_map',
        'pred_mask'
    ],

    overlay_fields=[
        ('image', ['anomaly_map'])
    ],
)

# 이미지 크기 축소
custom_visualization = custom_visualization.resize(
    (800, 600)
)

display(custom_visualization)


# ============================================================
# 12. 모델 저장
# ============================================================

custom_engine.trainer.save_checkpoint(
    RESULTS / 'KolektorSDD_patchcore.ckpt',
    weights_only=True
)

print("\n모델 저장 완료")