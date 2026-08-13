"""
1차 업무 과제: Hugging Face 이미지 데이터 전처리 + 이상치 필터링
- 기본: Hugging Face ethz/food101 데이터셋에서 이미지를 가져와 전처리
- 오프라인/설치 불가 환경: sample_images 폴더의 이미지 또는 synthetic 샘플을 사용

실행 예시
1) 패키지 설치: pip install -r requirements.txt
2) 실행: python image_preprocessing.py --num-images 5
3) 결과: preprocessed_samples/ 폴더에 처리 이미지 저장
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw


TARGET_SIZE = (224, 224)


def create_synthetic_images(output_dir: Path, count: int = 5) -> List[Path]:
    """인터넷 연결이 안 될 때 과제 검증용 샘플 이미지를 생성한다."""
    output_dir.mkdir(parents=True, exist_ok=True)
    paths: List[Path] = []
    for i in range(count):
        img = Image.new("RGB", (320, 240), (235, 230, 210))
        draw = ImageDraw.Draw(img)
        # 접시 형태
        draw.ellipse((45, 20, 275, 220), fill=(245, 245, 238), outline=(190, 190, 180), width=5)
        # 음식/색상 객체 형태
        for _ in range(8):
            x = random.randint(80, 230)
            y = random.randint(60, 175)
            r = random.randint(12, 35)
            color = random.choice([(210, 40, 30), (235, 120, 35), (70, 150, 55), (230, 190, 80)])
            draw.ellipse((x - r, y - r, x + r, y + r), fill=color)
        path = output_dir / f"sample_{i+1}.jpg"
        img.save(path, quality=95)
        paths.append(path)
    return paths


def load_images_from_huggingface(num_images: int) -> List[Image.Image]:
    """Hugging Face ethz/food101 데이터셋에서 이미지를 로드한다."""
    from datasets import load_dataset  # type: ignore

    dataset = load_dataset("ethz/food101", split=f"train[:{num_images}]")
    return [item["image"].convert("RGB") for item in dataset]


def load_images_from_folder(folder: Path, num_images: int) -> List[Image.Image]:
    extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    image_paths = [p for p in folder.iterdir() if p.suffix.lower() in extensions]
    image_paths = image_paths[:num_images]
    return [Image.open(p).convert("RGB") for p in image_paths]


def resize_image(image: np.ndarray) -> np.ndarray:
    return cv2.resize(image, TARGET_SIZE, interpolation=cv2.INTER_AREA)


def apply_grayscale(image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)


def normalize_for_display(image: np.ndarray) -> np.ndarray:
    """0~1 정규화 후 저장을 위해 다시 0~255 범위로 변환한다."""
    normalized = image.astype(np.float32) / 255.0
    return np.clip(normalized * 255.0, 0, 255).astype(np.uint8)


def remove_noise(image: np.ndarray) -> np.ndarray:
    return cv2.GaussianBlur(image, (5, 5), 0)


def augment_image(image: np.ndarray, index: int) -> np.ndarray:
    """좌우 반전, 회전, 색상 변화를 적용한다."""
    augmented = image.copy()
    if index % 2 == 0:
        augmented = cv2.flip(augmented, 1)
    h, w = augmented.shape[:2]
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle=5 + index * 2, scale=1.0)
    augmented = cv2.warpAffine(augmented, matrix, (w, h), borderMode=cv2.BORDER_REFLECT)
    hsv = cv2.cvtColor(augmented, cv2.COLOR_RGB2HSV)
    hsv[:, :, 0] = (hsv[:, :, 0].astype(int) + index * 4) % 180
    hsv[:, :, 2] = np.clip(hsv[:, :, 2].astype(int) + 8, 0, 255)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)


def is_anomaly(image: np.ndarray) -> Tuple[bool, str]:
    """너무 어둡거나/밝거나, 객체 영역이 너무 작은 이미지를 이상치로 판단한다."""
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    mean_brightness = float(np.mean(gray))
    if mean_brightness < 30:
        return True, "too_dark"
    if mean_brightness > 245:
        return True, "too_bright"

    # 배경과 구분되는 객체가 충분히 있는지 확인
    _, threshold = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(threshold, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    largest_area = max([cv2.contourArea(c) for c in contours], default=0)
    image_area = image.shape[0] * image.shape[1]
    if largest_area / image_area < 0.01:
        return True, "object_too_small"
    return False, "normal"


def preprocess(image: Image.Image, index: int) -> np.ndarray:
    image_np = np.array(image.convert("RGB"))
    image_np = resize_image(image_np)
    image_np = apply_grayscale(image_np)
    image_np = normalize_for_display(image_np)
    image_np = remove_noise(image_np)
    image_np = augment_image(image_np, index)
    return image_np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-images", type=int, default=5)
    parser.add_argument("--input-dir", type=str, default="sample_images")
    parser.add_argument("--output-dir", type=str, default="preprocessed_samples")
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parent
    input_dir = base_dir / args.input_dir
    output_dir = base_dir / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        images = load_images_from_huggingface(args.num_images)
        source = "Hugging Face ethz/food101"
    except Exception as exc:
        if not input_dir.exists() or len(list(input_dir.glob("*"))) == 0:
            create_synthetic_images(input_dir, args.num_images)
        images = load_images_from_folder(input_dir, args.num_images)
        source = f"local fallback: {input_dir.name} ({exc.__class__.__name__})"

    saved_count = 0
    for idx, image in enumerate(images, start=1):
        processed = preprocess(image, idx)
        anomaly, reason = is_anomaly(processed)
        if anomaly:
            print(f"skip image {idx}: {reason}")
            continue
        save_path = output_dir / f"processed_{idx:02d}.jpg"
        cv2.imwrite(str(save_path), cv2.cvtColor(processed, cv2.COLOR_RGB2BGR))
        saved_count += 1
        print(f"saved: {save_path}")

    print(f"source={source}")
    print(f"saved_count={saved_count}")


if __name__ == "__main__":
    main()
