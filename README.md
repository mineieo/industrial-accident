# industrial-accident

# 산재보험패널 학술대회 연구

**개인특성에 따른 산업 재해 유발 환경의 기계학습 기반 분석: 장애 사례 중심으로**

2026년 제11회 산재보험패널 학술대회 포스터 논문

## 데이터

- 산재보험패널 2차 코호트 5차년도 (근로복지공단, 2018-2022)
- Wave 1 기준 3,294명, 23개 변수
- 결과변수: 중증장해 여부 (장해등급 1-3급, 21.3%)

## 실행

```bash
# 최종 분석 (proxy 변수 제거 버전)
python analysis_v2.py
```

## 코드

| 파일 | 설명 |
|------|------|
| `analysis_v2.py` | 최종 분석 (EDA + LightGBM + SHAP + 시각화) |
| `analysis.py` | 초기 버전 (proxy 변수 포함, 참고용) |
| `analysis_part2.py` | 초기 SHAP 시각화 (참고용) |

## 결과 (results_v2/)

| 파일 | 내용 |
|------|------|
| `fig1_disability_distribution.png` | 장해등급 분포, 성별/연령대별 중증비율 |
| `fig2_environment_disability_rate.png` | 사업장 환경별 중증장해율 |
| `fig3_injury_heatmap.png` | 상해종류 × 상해부위 히트맵 |
| `fig4_shap_summary.png` | SHAP beeswarm plot |
| `fig5_shap_bar.png` | SHAP 변수 중요도 |
| `fig6_shap_dependence.png` | 상위 6개 변수 dependence plot |
| `fig7_gender_shap_profile.png` | 성별 SHAP 프로파일 비교 |
| `fig8_age_environment_shap.png` | 연령대별 환경 요인 중요도 |
| `fig9_high_risk_heatmaps.png` | 산업×종사상지위, 상해종류×연령 히트맵 |
| `fig10_risk_score_distribution.png` | 하위집단별 위험스코어 분포 |
| `fig11_risk_group_profile.png` | 상위/하위 25% 위험군 프로파일 (2×3) |
| `fig_shap_by_group.png` | 요인 그룹별 SHAP 기여도 (개인/상해/사업장) |
| `fig_network.png` | 변수 간 NMI 네트워크 |
| `analysis_results.json` | 수치 결과 (모델 성능, 변수 중요도, 위험군 중증률) |

## 주요 결과

- LR Accuracy 58.9% → LightGBM **74.3%** (+15.4%p)
- SHAP 기여도: 사업장 환경 **53.9%** > 상해 특성 37.9% > 개인 요인 8.2%
- 고위험군(상위 25%) 실제 중증률 **67.5%**, 저위험군(하위 25%) **0.0%**
- 최고 위험 조합: 산업분류 × 종사상지위 × 입사연도 × 법정퇴직금 → 예측 확률 89.4%
