# 산업용 전기 모터 정류자 표면 결함 이상 탐지

# 프로젝트 배경
산업용 정류자(commutator) 등 정밀 부품의 미세 균열·표면 결함은 크기가 작고 표면 텍스처·조명 변화에 민감해 기존 규칙 기반 검사나 육안 판별로는 한계가 있다. 반면 양산 환경에서는 불량 데이터가 적고 클래스 불균형이 심해, 대규모 결함 데이터와 정밀 픽셀 라벨링을 전제로 한 기존 방식은 적용 비용이 크다.
# 프로젝트 필요성
총 399장(결함 52장, 정상 347장)과 결함 마스크로 구성된 KolektorSDD를 활용하면, 소량 불량·불균형·미세 결함이라는 현장 조건에서 결함 탐지 및 위치 국소화 성능을 객관적으로 검증할 수 있다. 

# 문제정의
정상 이미지의 특징 분포를 학습한 후, 새로운 이미지에서 정상 분포와 다른 영역을 이상(Anomaly)으로 판정하는 비지도 이상 탐지 적용.
영상 내 미세 결함 검출하여 양/불 판정
<img width="567" height="426" alt="image" src="https://github.com/user-attachments/assets/8021ed6b-0d9c-46fe-bdd9-5e73370fadc8" />

# KolektorSDD 데이터셋 소개
KolektorSDD (Kolektor Surface-Defect Dataset)는 슬로베니아 류블랴나 대학교(University of Ljubljana)의 ViCoS 연구실과 제조 기업 Kolektor Group이 협력하여 구축한 산업용 표면 결함 검출(Surface Defect Detection) 벤치마크 데이터셋입니다. 

# 성능 비교
<img width="1225" height="168" alt="image" src="https://github.com/user-attachments/assets/84f1477e-a236-476f-8afc-585bb82526b8" />

<img width="782" height="472" alt="image" src="https://github.com/user-attachments/assets/365645dc-044d-49ed-a5ca-b89b6489eab6" />

PaDiM 기반 이상 탐지 모델은 전체 정확도 90.16%, 불량 검출 F1-score 88.24%, AUC-ROC 0.9610의 성능을 달성하였다. 특히 AUC-ROC가 0.9610으로 높은 수준의 판별 성능을 보였으며, 불량 이미지 52개 중 45개를 검출하여 약 86.54%의 불량 검출율(Recall)을 확보하였다.

