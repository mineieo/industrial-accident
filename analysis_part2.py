"""
분석 파이프라인 Part 2: SHAP interaction (간소화) + 방향 B 시각화
fig4, fig5는 이미 생성됨. fig6~fig10 생성.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
import seaborn as sns
from sklearn.model_selection import StratifiedGroupKFold
import lightgbm as lgb
import shap
import warnings, os, json

warnings.filterwarnings('ignore')
mpl.rcParams['font.family'] = 'Noto Serif CJK JP'
mpl.rcParams['axes.unicode_minus'] = False
OUT_DIR = 'results'

# ── 데이터 재로딩 (동일 전처리) ──
df_raw = pd.read_stata('pswci2_05_long.dta', convert_categoricals=False)
df = df_raw[df_raw['wave'] == 1].copy()
df['severe_disability'] = (df['disa6'] <= 3).astype(int)

person_vars = {
    'gender': '성별', 'age4': '연령대', 'edu': '최종학력',
    'accident': '재해유형', 'injurytype': '상해종류', 'injurypart': '상해부위', 'con16': '요양기간',
}
workplace_vars = {
    'C001001': '입사연도', 'C001002': '입사월', 'C002002': '산업분류', 'C003002': '직업분류',
    'C004001': '특수고용여부', 'C005001': '종사상지위', 'C006001': '근로시간형태',
    'C007001': '일자리종류', 'C008001': '주로일한장소', 'C009001': '교대제여부',
    'C010001': '주40시간근로', 'C011001': '노동조합유무',
    'C012001': '법정퇴직금제공', 'C012003': '누진퇴직금제공', 'C012005': '유급휴가제공',
}
health_vars = {
    'G001001': '건강회복정도', 'G002001': '통증횟수', 'G003001': '통증방해정도', 'G005001': '현재건강상태',
}
accident_vars = {
    'B001001': '응급처치여부', 'B002006': '이송소요시간', 'B003001': '의료기관선정방법',
    'B004001': '수술여부', 'B007001': '의사설명여부', 'B008001': '치료기간적정여부',
}
all_feature_vars = {**person_vars, **workplace_vars, **health_vars, **accident_vars}
feature_cols = list(all_feature_vars.keys())
available_cols = [c for c in feature_cols if c in df.columns and df[c].notna().sum() > 500]

target = 'severe_disability'
df_analysis = df[available_cols + [target, 'pid']].copy().dropna(subset=[target])
for c in available_cols:
    df_analysis[c] = df_analysis[c].fillna(-1)

X = df_analysis[available_cols]
y = df_analysis[target]

n_pos = y.sum()
n_neg = len(y) - n_pos
scale_pos_weight = n_neg / n_pos

# ── LightGBM + SHAP ──
print("LightGBM 학습...")
lgb_model = lgb.LGBMClassifier(
    n_estimators=300, max_depth=5, learning_rate=0.05,
    subsample=0.8, colsample_bytree=0.8,
    scale_pos_weight=scale_pos_weight, random_state=42, verbosity=-1,
)
lgb_model.fit(X, y)

print("SHAP 계산...")
explainer = shap.TreeExplainer(lgb_model)
shap_values_all = explainer.shap_values(X)
shap_values = shap_values_all[1] if isinstance(shap_values_all, list) else shap_values_all
print(f"  SHAP shape: {shap_values.shape}")

# ── SHAP 기반 상위 변수 파악 ──
mean_abs_shap = np.abs(shap_values).mean(axis=0)
top_feature_idx = np.argsort(mean_abs_shap)[::-1]
top_features = [(available_cols[i], all_feature_vars.get(available_cols[i], available_cols[i]), mean_abs_shap[i])
                for i in top_feature_idx[:10]]
print("\n상위 10개 변수:")
for rank, (col, name, val) in enumerate(top_features):
    print(f"  {rank+1}. {name} ({col}): {val:.4f}")

# ============================================================
# 그림 6: SHAP Dependence Plots (상위 변수 상호작용)
# ============================================================
print("\n그림 6: SHAP dependence plots...")
fig, axes = plt.subplots(2, 3, figsize=(18, 10))

# 상위 6개 변수에 대해 dependence plot
for idx, (col, name, _) in enumerate(top_features[:6]):
    ax = axes[idx // 3][idx % 3]
    shap.dependence_plot(
        col, shap_values, X,
        interaction_index='auto',
        ax=ax, show=False
    )
    ax.set_xlabel(name)
    ax.set_title(f'{name} SHAP Dependence', fontsize=11, fontweight='bold')

plt.suptitle('주요 변수별 SHAP Dependence (색상=자동 상호작용 변수)', fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(f'{OUT_DIR}/fig6_shap_dependence.png', dpi=150, bbox_inches='tight')
plt.close()
print("  fig6_shap_dependence.png 저장")

# ============================================================
# 그림 7: 성별 SHAP 프로파일 비교 (방향 B)
# ============================================================
print("그림 7: 성별 SHAP 프로파일...")
shap_df = pd.DataFrame(shap_values, columns=available_cols)
shap_df['gender'] = df_analysis['gender'].values
shap_df['age4'] = df_analysis['age4'].values

fig, axes = plt.subplots(1, 2, figsize=(16, 8))
for ax_idx, (gender_val, gender_name, color) in enumerate([(1, '남성', '#1976d2'), (2, '여성', '#e91e63')]):
    mask = shap_df['gender'] == gender_val
    if mask.sum() < 10:
        continue
    mean_shap = shap_df.loc[mask, available_cols].abs().mean().sort_values(ascending=True)
    top15 = mean_shap.tail(15)
    labels = [all_feature_vars.get(c, c) for c in top15.index]
    axes[ax_idx].barh(labels, top15.values, color=color)
    axes[ax_idx].set_title(f'{gender_name} (n={mask.sum()}) - 중요 변수 Top 15', fontsize=13, fontweight='bold')
    axes[ax_idx].set_xlabel('평균 |SHAP|')

plt.suptitle('성별에 따른 중증장해 위험 요인 차이', fontsize=15, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{OUT_DIR}/fig7_gender_shap_profile.png', dpi=150, bbox_inches='tight')
plt.close()
print("  fig7_gender_shap_profile.png 저장")

# ============================================================
# 그림 8: 연령대별 환경 변수 SHAP 비교 (방향 B)
# ============================================================
print("그림 8: 연령대별 환경 SHAP...")
env_cols = [c for c in available_cols if c.startswith('C') or c == 'con16']
age_labels = {1: '30대이하', 2: '40대', 3: '50대', 4: '60대이상'}

fig, ax = plt.subplots(figsize=(14, 8))
age_shap_data = {}
for age_val, age_name in age_labels.items():
    mask = shap_df['age4'] == age_val
    if mask.sum() >= 20:
        age_shap_data[age_name] = shap_df.loc[mask, env_cols].abs().mean()

age_shap_df = pd.DataFrame(age_shap_data)
age_shap_df.index = [all_feature_vars.get(c, c) for c in age_shap_df.index]
top_env = age_shap_df.mean(axis=1).sort_values(ascending=False).head(10).index
age_shap_df.loc[top_env].plot(kind='barh', ax=ax, width=0.7)
ax.set_title('연령대별 사업장 환경 요인의 중요도 차이', fontsize=14, fontweight='bold')
ax.set_xlabel('평균 |SHAP|')
ax.legend(title='연령대')
plt.tight_layout()
plt.savefig(f'{OUT_DIR}/fig8_age_environment_shap.png', dpi=150, bbox_inches='tight')
plt.close()
print("  fig8_age_environment_shap.png 저장")

# ============================================================
# 그림 9: 고위험 조합 시각화 (방향 A+B 통합)
# ============================================================
print("그림 9: 고위험 조합...")
risk_scores = lgb_model.predict_proba(X)[:, 1]

# 요양기간 × 상해종류 조합별 평균 위험도 히트맵
risk_df = df_analysis.copy()
risk_df['risk_score'] = risk_scores

con_labels = {1: '3개월미만', 2: '3-6개월', 3: '6-12개월', 4: '1-2년', 5: '2-3년', 6: '3년이상'}
injury_type_labels = {1: '골절', 2: '탈구', 3: '염좌', 4: '타박', 5: '절단',
                       6: '손상', 7: '화상', 8: '요통', 9: '이물', 10: '동상',
                       11: '중독', 12: '기타부상', 13: '질병', 14: '정신질환'}

fig, axes = plt.subplots(1, 2, figsize=(18, 7))

# 요양기간 × 상해종류
pivot1 = risk_df.pivot_table(values='risk_score', index='con16', columns='injurytype', aggfunc='mean')
count1 = risk_df.pivot_table(values='risk_score', index='con16', columns='injurytype', aggfunc='count')
pivot1 = pivot1.where(count1 >= 5)
pivot1 = pivot1.dropna(how='all', axis=0).dropna(how='all', axis=1)
pivot1.index = [con_labels.get(int(i), str(int(i))) for i in pivot1.index]
pivot1.columns = [injury_type_labels.get(int(c), str(int(c))) for c in pivot1.columns]
sns.heatmap(pivot1 * 100, annot=True, fmt='.0f', cmap='YlOrRd', ax=axes[0],
            linewidths=0.5, cbar_kws={'label': '평균 위험 스코어 (%)'})
axes[0].set_title('요양기간 × 상해종류\n평균 중증장해 위험 스코어', fontsize=12, fontweight='bold')

# 산업분류 × 종사상지위
industry_labels = {1: '농림어업', 2: '광업', 3: '제조업', 4: '전기/가스', 5: '하수/폐기물',
                    6: '건설업', 7: '도매/소매', 8: '운수/창고', 9: '숙박/음식',
                    10: '정보통신', 11: '금융/보험', 12: '부동산', 13: '전문과학기술',
                    14: '사업시설관리', 15: '공공행정', 16: '교육', 17: '보건/사회복지',
                    18: '예술/스포츠', 19: '기타서비스'}
status_labels = {1: '상용직', 2: '임시직', 3: '일용직', 4: '자영업'}

pivot2 = risk_df.pivot_table(values='risk_score', index='C002002', columns='C005001', aggfunc='mean')
count2 = risk_df.pivot_table(values='risk_score', index='C002002', columns='C005001', aggfunc='count')
pivot2 = pivot2.where(count2 >= 5)
pivot2 = pivot2.dropna(how='all', axis=0).dropna(how='all', axis=1)
pivot2.index = [industry_labels.get(int(i), str(int(i))) for i in pivot2.index]
pivot2.columns = [status_labels.get(int(c), str(int(c))) for c in pivot2.columns]
sns.heatmap(pivot2 * 100, annot=True, fmt='.0f', cmap='YlOrRd', ax=axes[1],
            linewidths=0.5, cbar_kws={'label': '평균 위험 스코어 (%)'})
axes[1].set_title('산업분류 × 종사상지위\n평균 중증장해 위험 스코어', fontsize=12, fontweight='bold')

plt.tight_layout()
plt.savefig(f'{OUT_DIR}/fig9_high_risk_heatmaps.png', dpi=150, bbox_inches='tight')
plt.close()
print("  fig9_high_risk_heatmaps.png 저장")

# ============================================================
# 그림 10: 위험 스코어 분포 by 하위집단
# ============================================================
print("그림 10: 위험 스코어 분포...")
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# 성별
for gender_val, gender_name, color in [(1, '남성', '#1976d2'), (2, '여성', '#e91e63')]:
    mask = risk_df['gender'] == gender_val
    axes[0].hist(risk_df.loc[mask, 'risk_score'], bins=30, alpha=0.6,
                 label=f'{gender_name} (n={mask.sum()})', color=color, density=True)
axes[0].set_title('성별 위험 스코어 분포', fontsize=12, fontweight='bold')
axes[0].set_xlabel('중증장해 위험 스코어')
axes[0].legend()

# 연령대
colors_age = ['#66bb6a', '#42a5f5', '#ffa726', '#ef5350']
for (age_val, age_name), color in zip(age_labels.items(), colors_age):
    mask = risk_df['age4'] == age_val
    if mask.sum() > 10:
        axes[1].hist(risk_df.loc[mask, 'risk_score'], bins=30, alpha=0.5,
                     label=f'{age_name} (n={mask.sum()})', color=color, density=True)
axes[1].set_title('연령대별 위험 스코어 분포', fontsize=12, fontweight='bold')
axes[1].set_xlabel('중증장해 위험 스코어')
axes[1].legend()

# 요양기간
for con_val, con_name in con_labels.items():
    mask = risk_df['con16'] == con_val
    if mask.sum() > 30:
        axes[2].hist(risk_df.loc[mask, 'risk_score'], bins=30, alpha=0.5,
                     label=f'{con_name} (n={mask.sum()})', density=True)
axes[2].set_title('요양기간별 위험 스코어 분포', fontsize=12, fontweight='bold')
axes[2].set_xlabel('중증장해 위험 스코어')
axes[2].legend(fontsize=8)

plt.tight_layout()
plt.savefig(f'{OUT_DIR}/fig10_risk_score_distribution.png', dpi=150, bbox_inches='tight')
plt.close()
print("  fig10_risk_score_distribution.png 저장")

# ============================================================
# 그림 11 (보너스): 상위 위험군 vs 하위 위험군 프로파일 비교
# ============================================================
print("그림 11: 상위/하위 위험군 프로파일...")
risk_df['risk_group'] = pd.qcut(risk_df['risk_score'], q=4, labels=['Low', 'Mid-Low', 'Mid-High', 'High'])

fig, axes = plt.subplots(2, 3, figsize=(18, 10))
profile_vars = [
    ('gender', '성별', {1: '남성', 2: '여성'}),
    ('age4', '연령대', age_labels),
    ('C005001', '종사상지위', status_labels),
    ('C007001', '일자리종류', {1: '정규직', 2: '기간제', 3: '파견', 4: '용역', 5: '특수고용', 6: '독립도급', 7: '가내', 8: '무급가족', 9: '기타'}),
    ('con16', '요양기간', con_labels),
    ('injurytype', '상해종류', injury_type_labels),
]

for idx, (col, title, label_map) in enumerate(profile_vars):
    ax = axes[idx // 3][idx % 3]
    if col not in risk_df.columns:
        continue
    temp = risk_df[risk_df[col] > 0]  # -1 (결측) 제외
    ct = pd.crosstab(temp['risk_group'], temp[col], normalize='index')
    ct.columns = [label_map.get(int(c), str(int(c))) for c in ct.columns]
    # 상위 8개만
    if len(ct.columns) > 8:
        top_cats = ct.loc['High'].sort_values(ascending=False).head(8).index
        ct = ct[top_cats]
    ct.loc[['Low', 'High']].T.plot(kind='barh', ax=ax, width=0.7)
    ax.set_title(f'{title}: Low vs High 위험군', fontsize=11, fontweight='bold')
    ax.set_xlabel('비율')
    ax.legend(title='위험군')

plt.suptitle('상위 25% vs 하위 25% 위험군 프로파일 비교', fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(f'{OUT_DIR}/fig11_risk_group_profile.png', dpi=150, bbox_inches='tight')
plt.close()
print("  fig11_risk_group_profile.png 저장")

# ============================================================
# 결과 저장
# ============================================================
# Load XGBoost results from part 1 if available
xgb_results = {}
results = {
    'data': {
        'n_samples': len(X),
        'n_features': X.shape[1],
        'severe_rate': float(y.mean()),
        'n_severe': int(y.sum()),
        'n_not_severe': int(len(y) - y.sum()),
    },
    'top_features': [
        {'rank': i+1, 'name': name, 'col': col, 'mean_abs_shap': float(val)}
        for i, (col, name, val) in enumerate(top_features)
    ],
    'risk_group_severe_rate': {
        group: float(risk_df.loc[risk_df['risk_group'] == group, 'severe_disability'].mean())
        for group in ['Low', 'Mid-Low', 'Mid-High', 'High']
    },
    'figures': [
        'fig1_disability_distribution.png',
        'fig2_environment_disability_rate.png',
        'fig3_injury_heatmap.png',
        'fig4_shap_summary.png',
        'fig5_shap_bar.png',
        'fig6_shap_dependence.png',
        'fig7_gender_shap_profile.png',
        'fig8_age_environment_shap.png',
        'fig9_high_risk_heatmaps.png',
        'fig10_risk_score_distribution.png',
        'fig11_risk_group_profile.png',
    ],
}

with open(f'{OUT_DIR}/analysis_results.json', 'w', encoding='utf-8') as f:
    json.dump(results, f, ensure_ascii=False, indent=2, default=str)

print(f"\n결과 저장 완료: {OUT_DIR}/analysis_results.json")
print("\n위험군별 중증장해 실제 비율:")
for group, rate in results['risk_group_severe_rate'].items():
    print(f"  {group}: {rate:.1%}")

print("\n완료!")
