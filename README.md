# DSPrompt: Style-Content Disentangled Prompt Learning for Domain Generalization

CLIP의 이미지 특징을 **내용(Content)** 과 **스타일(Style)** 로 분리하고, 스타일 정보로 텍스트 특징을 보정해 **처음 보는 도메인에서도 강건하게 분류**하는 도메인 일반화(Domain Generalization) 프레임워크입니다.

---

## 연구 배경

실제 환경의 데이터는 학습 데이터와 분포가 다릅니다. 같은 "강아지"라도 사진, 그림, 만화, 스케치처럼 **표현 방식(스타일)** 이 다르면 모델 성능이 크게 떨어집니다(Covariate Shift).

CLIP은 대규모 이미지-텍스트 쌍으로 학습되어 강한 일반화 능력을 가졌습니다. 하지만 CoOp, CLIP-Adapter 같은 기존 적응 기법은 **하나의 이미지 표현**에 내용과 스타일을 섞어 사용합니다. 그래서 도메인에 따른 스타일 변화를 제대로 다루지 못합니다.

DSPrompt는 다음 두 가지 아이디어로 이 문제를 해결합니다.

- **분리(Decouple):** 이미지 특징에서 내용과 스타일을 명시적으로 분리합니다.
- **보정(Residual):** 분리한 스타일 정보로 텍스트 특징을 보정해, 이미지와 텍스트를 도메인에 맞게 정렬합니다.

---

## 제안 방법

![DSPrompt Architecture](assets/architecture.png)

### 구성 요소

| 모듈 | 역할 |
|---|---|
| **Image Encoder 𝒱 / Text Encoder ℒ** | 사전학습된 CLIP ViT-B/16 인코더 (고정) |
| **Content Adapter** | 이미지 특징 $z_{ori}$에서 스타일에 흔들리지 않는 내용 특징 $z_c$를 추출해 분류에 사용 |
| **Style Encoder** | 이미지 특징에서 스타일 특징 $z_s$를 추출 |
| **Style Adapter** | 스타일 특징으로 텍스트 보정량 $\delta$를 생성 |
| **Text Modulation** | $t_{mod} = t_{base} + \lambda \cdot \delta$ 로 텍스트 특징을 스타일에 맞게 보정 |

### 특징 공간 스타일 섞기 (Feature-level Style Perturbation)

AdaIN 방식으로 배치 내 다른 샘플의 평균·표준편차를 섞어, **스타일만 바뀐 특징** $z^{pert}$를 만듭니다.

$$
z_i^{pert} = \sigma_j \cdot \frac{z_i - \mu_i}{\sigma_i} + \mu_j
$$

이미지를 다시 인코딩하지 않고 특징 공간에서 바로 섞기 때문에, **CLIP을 한 번만 통과(single forward pass)** 해도 원본과 변형본 두 가지 시점으로 학습할 수 있습니다. 도메인 라벨도 필요 없습니다.

### 학습 목적 함수

$$
\mathcal{L}_{Final} = \mathcal{L}_{cls} + \lambda_{inv}\mathcal{L}_{inv} + \lambda_{sens}\mathcal{L}_{sens} + \lambda_{styinv}\mathcal{L}_{styinv}
$$

| 손실 | 학습 대상 | 의미 |
|---|---|---|
| $\mathcal{L}_{inv}$ | Content Adapter | 스타일이 바뀌어도 내용 특징이 같도록 만듦 (코사인 유사도 + GRL 기반 판별기) |
| $\mathcal{L}_{sens}$ | Style Encoder | 원본과 변형본의 스타일 특징이 충분히 멀어지도록 만듦 (마진 $m$ + 스타일 판별기) |
| $\mathcal{L}_{styinv}$ | Style Adapter | 스타일이 바뀌어도 클래스 예측 분포가 일정하도록 KL 발산으로 제약 |

---

## 실험 결과

백본은 **CLIP ViT-B/16**이고, 모든 결과는 3개 시드의 평균 정확도(%)입니다.

### Single-source Domain Generalization

하나의 소스 도메인으로만 학습하고, 나머지 도메인에서 각각 평가했습니다.

| Method | PACS | VLCS | Office-Home |
|---|:---:|:---:|:---:|
| Linear Probing | 90.3 | 75.0 | 76.1 |
| CoOp | 92.5 | 76.7 | 81.6 |
| CoCoOp | 92.7 | 75.5 | 82.2 |
| IVLP | 92.6 | 76.8 | 81.4 |
| MaPLe | 93.4 | 77.0 | 82.0 |
| **DSPrompt (Ours)** | **96.5** | **81.2** | **83.0** |

### Multi-source Domain Generalization (Leave-one-domain-out)

N−1개의 도메인으로 학습하고, 남은 하나의 도메인에서 평가했습니다.

| Method | PACS | VLCS | Office-Home |
|---|:---:|:---:|:---:|
| Linear Probing | 96.1 | 81.1 | 82.1 |
| CoOp | 96.5 | 80.1 | 84.3 |
| CoCoOp | 96.4 | 81.7 | 84.1 |
| IVLP | 96.9 | 81.7 | **84.9** |
| MaPLe | 96.7 | 81.8 | 84.6 |
| **DSPrompt (Ours)** | **97.1** | **84.2** | 83.6 |

- Single-source 설정의 세 벤치마크 모두에서 최고 성능을 달성했습니다.
- Multi-source 설정에서는 PACS와 VLCS에서 최고 성능을, Office-Home에서는 기존 기법과 비슷한 성능을 보였습니다.

### 스타일 특징 시각화

![Style feature UMAP](assets/style_umap.png)

Style Encoder가 추출한 스타일 특징을 PACS 데이터셋에서 UMAP으로 시각화했습니다. 왼쪽은 클래스별, 오른쪽은 도메인별로 색을 칠한 결과입니다.

도메인별로 보면 photo, art_painting, cartoon, sketch가 뚜렷하게 나뉩니다. 도메인 라벨 없이 학습했는데도 Style Encoder가 도메인별 스타일 차이를 잘 포착했다는 뜻입니다.

---

## 결론

- 도메인 라벨 없이 CLIP 특징 공간에서 **내용과 스타일을 명시적으로 분리**하는 DSPrompt를 제안했습니다.
- 내용은 분류에, 스타일은 텍스트 보정에 사용해 의미는 보존하면서 도메인에 맞는 정렬을 달성했습니다.
- 특징 공간 스타일 섞기로 **CLIP 한 번 통과만으로** 두 시점 학습이 가능해 효율적입니다.
- 여러 도메인 일반화 벤치마크에서 일관된 성능 향상을 확인했습니다.

---

## Citation

```bibtex
@inproceedings{go2026dsprompt,
  title     = {DSPrompt: Style-Content Disentangled Prompt Learning for Domain Generalization},
  author    = {Go, Yeejin and Lee, Sangmin},
  booktitle = {IEEE International Conference on Industrial Engineering and Applications (ICIEA)},
  year      = {2026}
}
```
