# Git 기반 이미지 전처리 실습

## 1. 과제 개요
이 프로젝트는 Git을 활용해 이미지 전처리 코드를 관리하고, Hugging Face `ethz/food101` 데이터셋 이미지를 AI 학습에 사용할 수 있는 형태로 전처리하는 실습입니다.

## 2. 주요 기능
- 이미지 크기 조정: `224x224`
- Grayscale 변환 및 Normalize 적용
- Gaussian Blur를 활용한 노이즈 제거
- 좌우 반전, 회전, 색상 변화 기반 데이터 증강
- 너무 밝거나 어두운 이미지, 객체 크기가 작은 이미지 필터링
- 처리된 이미지 5장을 `preprocessed_samples/` 폴더에 저장

## 3. 실행 방법
```bash
pip install -r requirements.txt
python image_preprocessing.py --num-images 5
```

인터넷 연결 또는 `datasets` 설치가 불가능한 환경에서는 `sample_images/` 폴더의 로컬 샘플 이미지를 사용합니다.

## 4. Git 수행 과정
```bash
git init
git add .
git commit -m "Initial commit"
git branch feature/image-processing
git checkout feature/image-processing
git add image_preprocessing.py README.md preprocessed_samples/
git commit -m "Add image preprocessing script"
git push origin feature/image-processing
```

GitHub에서 `feature/image-processing` 브랜치를 기준으로 Pull Request를 생성한 뒤 코드 리뷰 및 Merge 과정을 진행합니다.

## 5. 폴더 구조
```text
.
├── image_preprocessing.py
├── requirements.txt
├── README.md
├── sample_images/
└── preprocessed_samples/
```

## 6. 결과 요약
이미지 전처리 파이프라인을 통해 원본 이미지를 AI 학습 입력 크기인 `224x224`로 통일하고, 노이즈 제거 및 데이터 증강을 적용했습니다. 또한 밝기와 객체 크기를 기준으로 이상치를 필터링하여 학습 품질을 낮출 수 있는 이미지를 제외하도록 구현했습니다.
