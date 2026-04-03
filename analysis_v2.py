"""
산재보험패널 분석 v2
- 요양기간, 건강회복정도, 통증 관련 변수 제거 (결과의 proxy)
- 재해 시점에 이미 결정된 변수만 사용
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
import seaborn as sns
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import xgboost as xgb
import lightgbm as lgb
import shap
import warnings, os, json

warnings.filterwarnings('ignore')
mpl.rcParams['font.family'] = 'Noto Serif CJK JP'
mpl.rcParams['axes.unicode_minus'] = False

OUT_DIR = 'results_v2'
os.makedirs(OUT_DIR, exist_ok=True)

# ============================================================
# 1. 데이터 로딩 + 변수 선별 (proxy 변수 제거)
# ============================================================
print("=" * 60)
print("1단계: 데이터 로딩 (proxy 변수 제거)")
print("=" * 60)

df_raw = pd.read_stata('pswci2_05_long.dta', convert_categoricals=False)
df = df_raw[df_raw['wave'] == 1].copy()
df['severe_disability'] = (df['disa6'] <= 3).astype(int)

# ── 재해 시점/이전에 결정된 변수만 ──
person_vars = {
    'gender': '성별',
    'age4': '연령대',
    'edu': '최종학력',
    'accident': '재해유형',
    'injurytype': '상해종류',
    'injurypart': '상해부위',
}

workplace_vars = {
    'C001001': '입사연도',
    'C002002': '산업분류',
    'C003002': '직업분류',
    'C004001': '특수고용여부',
    'C005001': '종사상지위',
    'C006001': '근로시간형태',
    'C007001': '일자리종류',
    'C008001': '주로일한장소',
    'C009001': '교대제여부',
    'C010001': '주40시간근로',
    'C011001': '노동조합유무',
    'C011002': '노동조합가입',
    'C012001': '법정퇴직금제공',
    'C012003': '누진퇴직금제공',
    'C012005': '유급휴가제공',
}

# 재해 시점 의료 변수 (재해 직후 상황, 사후 회복이 아님)
medical_vars = {
    'B001001': '응급처치여부',
    'B002006': '이송소요시간',
    'B004001': '수술여부',
}

# 제거: con16(요양기간), G001001(건강회복), G002001(통증횟수),
#       G003001(통증방해), G005001(현재건강), B003001(의료기관선정),
#       B007001(의사설명), B008001(치료적정) → 모두 사후 변수

all_feature_vars = {**person_vars, **workplace_vars, **medical_vars}
feature_cols = list(all_feature_vars.keys())
available_cols = [c for c in feature_cols if c in df.columns and df[c].notna().sum() > 500]

print(f"사용 변수: {len(available_cols)}개")
print("\n제거된 proxy 변수: 요양기간, 건강회복정도, 통증횟수, 통증방해정도, 현재건강상태,")
print("                  의료기관선정방법, 의사설명여부, 치료기간적정여부")
print("\n사용 변수 목록:")
for c in available_cols:
    n = df[c].notna().sum()
    label = all_feature_vars.get(c, c)
    print(f"  {c} ({label}): {n} valid, {df[c].nunique()} unique")

target = 'severe_disability'
df_analysis = df[available_cols + [target, 'pid']].copy().dropna(subset=[target])
for c in available_cols:
    df_analysis[c] = df_analysis[c].fillna(-1)

X = df_analysis[available_cols]
y = df_analysis[target]
groups = df_analysis['pid']

n_pos = y.sum()
n_neg = len(y) - n_pos
scale_pos_weight = n_neg / n_pos
print(f"\nX: {X.shape}, 중증: {n_pos} ({y.mean():.1%}), 비중증: {n_neg}")

# ============================================================
# 2. EDA 시각화
# ============================================================
print("\n" + "=" * 60)
print("2단계: EDA 시각화")
print("=" * 60)

# ── 그림 1: 장해등급 분포 + 개인특성별 중증비율 ──
fig, axes = plt.subplots(1, 3, figsize=(16, 5))

disa6_labels = {1: '1-3급\n(중증)', 2: '4-7급', 3: '8-9급', 4: '10-12급', 5: '13-14급', 6: '장해없음'}
disa6_counts = df['disa6'].value_counts().sort_index()
colors = ['#d32f2f', '#e64a19', '#f57c00', '#fbc02d', '#7cb342', '#2196f3']
bars = axes[0].bar([disa6_labels.get(k, str(k)) for k in disa6_counts.index],
                    disa6_counts.values, color=colors)
axes[0].set_title('장해등급 분포 (6범주)', fontsize=14, fontweight='bold')
axes[0].set_ylabel('인원수')
for bar, val in zip(bars, disa6_counts.values):
    axes[0].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 30,
                 f'{val}', ha='center', fontsize=9)

gender_disa = pd.crosstab(df['gender'], df['severe_disability'], normalize='index')
gender_disa.index = ['남성', '여성']
gender_disa.columns = ['경미/없음', '중증장해']
gender_disa.plot(kind='bar', ax=axes[1], color=['#42a5f5', '#ef5350'], rot=0)
axes[1].set_title('성별 × 중증장해 비율', fontsize=14, fontweight='bold')
axes[1].set_ylabel('비율')

age_labels_map = {1: '30대이하', 2: '40대', 3: '50대', 4: '60대이상'}
age_disa = pd.crosstab(df['age4'], df['severe_disability'], normalize='index')
age_disa.index = [age_labels_map.get(a, str(a)) for a in age_disa.index]
age_disa.columns = ['경미/없음', '중증장해']
age_disa.plot(kind='bar', ax=axes[2], color=['#42a5f5', '#ef5350'], rot=0)
axes[2].set_title('연령대 × 중증장해 비율', fontsize=14, fontweight='bold')
axes[2].set_ylabel('비율')

plt.tight_layout()
plt.savefig(f'{OUT_DIR}/fig1_disability_distribution.png', dpi=150, bbox_inches='tight')
plt.close()
print("  fig1 저장")

# ── 그림 2: 사업장 환경별 중증장해율 ──
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
env_plots = [
    ('C005001', '종사상지위', {1: '상용직', 2: '임시직', 3: '일용직', 4: '자영업'}),
    ('C007001', '일자리종류', {1: '정규직', 2: '기간제', 3: '파견', 4: '용역', 5: '특수고용',
                              6: '독립도급', 7: '가내', 8: '무급가족', 9: '기타'}),
    ('C009001', '교대제여부', {1: '예', 2: '아니오'}),
    ('C010001', '주40시간근로', {1: '예', 2: '아니오'}),
    ('C011001', '노동조합유무', {1: '있음', 2: '없음', 3: '모름'}),
    ('edu', '최종학력', {1: '무학', 2: '초졸', 3: '중졸', 4: '고졸', 5: '대졸이상'}),
]
for idx, (col, title, label_map) in enumerate(env_plots):
    ax = axes[idx // 3][idx % 3]
    temp = df.dropna(subset=[col, 'severe_disability'])
    grouped = temp.groupby(col)['severe_disability'].agg(['mean', 'count'])
    grouped = grouped[grouped['count'] >= 15]
    labels = [label_map.get(int(k), str(int(k))) for k in grouped.index]
    bars = ax.bar(labels, grouped['mean'] * 100, color='#ef5350', alpha=0.8)
    ax.set_title(f'{title}별 중증장해율', fontsize=12, fontweight='bold')
    ax.set_ylabel('중증장해율 (%)')
    ax.tick_params(axis='x', rotation=45)
    for bar, (_, row) in zip(bars, grouped.iterrows()):
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.3,
                f'n={int(row["count"])}', ha='center', fontsize=8)
plt.tight_layout()
plt.savefig(f'{OUT_DIR}/fig2_environment_disability_rate.png', dpi=150, bbox_inches='tight')
plt.close()
print("  fig2 저장")

# ── 그림 3: 상해종류 × 상해부위 히트맵 ──
injury_type_labels = {1: '골절', 2: '탈구', 3: '염좌', 4: '타박', 5: '절단',
                       6: '손상', 7: '화상', 8: '요통', 9: '이물', 10: '동상',
                       11: '중독', 12: '기타부상', 13: '질병', 14: '정신질환'}
injury_part_labels = {1: '눈', 2: '귀', 3: '코', 4: '치아', 5: '안면',
                       6: '머리/목', 7: '허리/등', 8: '가슴/배', 9: '팔/어깨',
                       10: '손/손가락', 11: '다리/엉덩이', 12: '발/발가락',
                       13: '내장', 14: '신경', 15: '피부', 16: '전신',
                       17: '외부장해', 18: '비뇨생식', 19: '정신', 20: '기타', 21: '해당없음'}

temp = df.dropna(subset=['injurytype', 'injurypart', 'severe_disability'])
pivot = temp.pivot_table(values='severe_disability', index='injurytype', columns='injurypart', aggfunc='mean')
count_pivot = temp.pivot_table(values='severe_disability', index='injurytype', columns='injurypart', aggfunc='count')
pivot = pivot.where(count_pivot >= 10).dropna(how='all', axis=0).dropna(how='all', axis=1)
pivot.index = [injury_type_labels.get(int(i), str(int(i))) for i in pivot.index]
pivot.columns = [injury_part_labels.get(int(c), str(int(c))) for c in pivot.columns]

fig, ax = plt.subplots(figsize=(14, 8))
sns.heatmap(pivot * 100, annot=True, fmt='.0f', cmap='YlOrRd', ax=ax,
            cbar_kws={'label': '중증장해율 (%)'}, linewidths=0.5)
ax.set_title('상해종류 × 상해부위별 중증장해율 (%)', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{OUT_DIR}/fig3_injury_heatmap.png', dpi=150, bbox_inches='tight')
plt.close()
print("  fig3 저장")

# ============================================================
# 3. 모델링
# ============================================================
print("\n" + "=" * 60)
print("3단계: 모델링 (proxy 변수 제거)")
print("=" * 60)

sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)

# XGBoost
xgb_preds = np.zeros(len(X))
xgb_scores = []
for fold, (train_idx, val_idx) in enumerate(sgkf.split(X, y, groups)):
    X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]
    y_tr, y_val = y.iloc[train_idx], y.iloc[val_idx]
    model = xgb.XGBClassifier(
        n_estimators=300, max_depth=5, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight, random_state=42,
        eval_metric='logloss', early_stopping_rounds=30, verbosity=0,
    )
    model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
    preds = model.predict_proba(X_val)[:, 1]
    xgb_preds[val_idx] = preds
    auc = roc_auc_score(y_val, preds)
    ap = average_precision_score(y_val, preds)
    xgb_scores.append({'fold': fold, 'auc': auc, 'ap': ap})
    print(f"  XGB Fold {fold}: AUC={auc:.4f}, AP={ap:.4f}")

mean_xgb_auc = np.mean([s['auc'] for s in xgb_scores])
mean_xgb_ap = np.mean([s['ap'] for s in xgb_scores])
print(f"  XGBoost Mean AUC: {mean_xgb_auc:.4f}, AP: {mean_xgb_ap:.4f}")

# Logistic Regression baseline
lr_preds = np.zeros(len(X))
lr_scores = []
for fold, (train_idx, val_idx) in enumerate(sgkf.split(X, y, groups)):
    X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]
    y_tr, y_val = y.iloc[train_idx], y.iloc[val_idx]
    pipe = Pipeline([('scaler', StandardScaler()),
                     ('lr', LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42))])
    pipe.fit(X_tr, y_tr)
    preds = pipe.predict_proba(X_val)[:, 1]
    lr_preds[val_idx] = preds
    lr_scores.append(roc_auc_score(y_val, preds))

print(f"  LR baseline AUC: {np.mean(lr_scores):.4f}")
print(f"  XGBoost improvement: +{mean_xgb_auc - np.mean(lr_scores):.4f}")

# ============================================================
# 4. SHAP 분석
# ============================================================
print("\n" + "=" * 60)
print("4단계: SHAP 분석")
print("=" * 60)

lgb_model = lgb.LGBMClassifier(
    n_estimators=300, max_depth=5, learning_rate=0.05,
    subsample=0.8, colsample_bytree=0.8,
    scale_pos_weight=scale_pos_weight, random_state=42, verbosity=-1,
)
lgb_model.fit(X, y)

explainer = shap.TreeExplainer(lgb_model)
shap_values_all = explainer.shap_values(X)
shap_values = shap_values_all[1] if isinstance(shap_values_all, list) else shap_values_all
print(f"  SHAP shape: {shap_values.shape}")

mean_abs_shap = np.abs(shap_values).mean(axis=0)
top_idx = np.argsort(mean_abs_shap)[::-1]
top_features = [(available_cols[i], all_feature_vars.get(available_cols[i], available_cols[i]), mean_abs_shap[i])
                for i in top_idx[:15]]

print("\n상위 변수 (proxy 제거 후):")
for rank, (col, name, val) in enumerate(top_features):
    print(f"  {rank+1}. {name} ({col}): {val:.4f}")

X_display = X.rename(columns=all_feature_vars)

# ── 그림 4: SHAP Summary ──
fig, ax = plt.subplots(figsize=(12, 10))
shap.summary_plot(shap_values, X_display, max_display=20, show=False)
plt.title('중증장해 예측 변수 중요도 (proxy 제거 후)', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{OUT_DIR}/fig4_shap_summary.png', dpi=150, bbox_inches='tight')
plt.close()
print("  fig4 저장")

# ── 그림 5: SHAP Bar ──
fig, ax = plt.subplots(figsize=(10, 8))
shap.summary_plot(shap_values, X_display, plot_type='bar', max_display=20, show=False)
plt.title('평균 |SHAP| (proxy 제거 후)', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{OUT_DIR}/fig5_shap_bar.png', dpi=150, bbox_inches='tight')
plt.close()
print("  fig5 저장")

# ── 그림 6: SHAP Dependence (상위 6개) ──
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
for idx, (col, name, _) in enumerate(top_features[:6]):
    ax = axes[idx // 3][idx % 3]
    shap.dependence_plot(col, shap_values, X, interaction_index='auto', ax=ax, show=False)
    ax.set_xlabel(name)
    ax.set_title(f'{name}', fontsize=11, fontweight='bold')
plt.suptitle('주요 변수 SHAP Dependence (proxy 제거 후)', fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(f'{OUT_DIR}/fig6_shap_dependence.png', dpi=150, bbox_inches='tight')
plt.close()
print("  fig6 저장")

# ============================================================
# 5. 방향 B: 개인 이질성 분석
# ============================================================
print("\n" + "=" * 60)
print("5단계: 개인 이질성 분석 (방향 B)")
print("=" * 60)

shap_df = pd.DataFrame(shap_values, columns=available_cols)
shap_df['gender'] = df_analysis['gender'].values
shap_df['age4'] = df_analysis['age4'].values

# ── 그림 7: 성별 SHAP 프로파일 비교 ──
fig, axes = plt.subplots(1, 2, figsize=(16, 8))
for ax_idx, (gv, gn, color) in enumerate([(1, '남성', '#1976d2'), (2, '여성', '#e91e63')]):
    mask = shap_df['gender'] == gv
    if mask.sum() < 10:
        continue
    mean_s = shap_df.loc[mask, available_cols].abs().mean().sort_values(ascending=True).tail(15)
    labels = [all_feature_vars.get(c, c) for c in mean_s.index]
    axes[ax_idx].barh(labels, mean_s.values, color=color)
    axes[ax_idx].set_title(f'{gn} (n={mask.sum()}) 중요 변수 Top 15', fontsize=13, fontweight='bold')
    axes[ax_idx].set_xlabel('평균 |SHAP|')
plt.suptitle('성별에 따른 중증장해 위험 요인 차이 (proxy 제거)', fontsize=15, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{OUT_DIR}/fig7_gender_shap_profile.png', dpi=150, bbox_inches='tight')
plt.close()
print("  fig7 저장")

# ── 그림 8: 연령대별 사업장 환경 SHAP 비교 ──
env_cols = [c for c in available_cols if c.startswith('C')]
age_labels = {1: '30대이하', 2: '40대', 3: '50대', 4: '60대이상'}

fig, ax = plt.subplots(figsize=(14, 8))
age_shap_data = {}
for av, an in age_labels.items():
    mask = shap_df['age4'] == av
    if mask.sum() >= 20:
        age_shap_data[an] = shap_df.loc[mask, env_cols].abs().mean()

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
print("  fig8 저장")

# ── 그림 9: 고위험 조합 히트맵 ──
risk_scores = lgb_model.predict_proba(X)[:, 1]
risk_df = df_analysis.copy()
risk_df['risk_score'] = risk_scores

industry_labels = {1: '농림어업', 2: '광업', 3: '제조업', 4: '전기/가스', 5: '하수/폐기물',
                    6: '건설업', 7: '도매/소매', 8: '운수/창고', 9: '숙박/음식',
                    10: '정보통신', 11: '금융/보험', 12: '부동산', 13: '전문과학',
                    14: '사업시설관리', 15: '공공행정', 16: '교육', 17: '보건/복지',
                    18: '예술/스포츠', 19: '기타서비스'}
status_labels = {1: '상용직', 2: '임시직', 3: '일용직', 4: '자영업'}

fig, axes = plt.subplots(1, 2, figsize=(18, 7))

# 산업 × 종사상지위
pivot1 = risk_df.pivot_table(values='risk_score', index='C002002', columns='C005001', aggfunc='mean')
count1 = risk_df.pivot_table(values='risk_score', index='C002002', columns='C005001', aggfunc='count')
pivot1 = pivot1.where(count1 >= 5).dropna(how='all', axis=0).dropna(how='all', axis=1)
pivot1.index = [industry_labels.get(int(i), str(int(i))) for i in pivot1.index]
pivot1.columns = [status_labels.get(int(c), str(int(c))) for c in pivot1.columns]
sns.heatmap(pivot1 * 100, annot=True, fmt='.0f', cmap='YlOrRd', ax=axes[0],
            linewidths=0.5, cbar_kws={'label': '평균 위험 스코어 (%)'})
axes[0].set_title('산업분류 × 종사상지위\n평균 중증장해 위험 스코어', fontsize=12, fontweight='bold')

# 상해종류 × 연령대
pivot2 = risk_df.pivot_table(values='risk_score', index='injurytype', columns='age4', aggfunc='mean')
count2 = risk_df.pivot_table(values='risk_score', index='injurytype', columns='age4', aggfunc='count')
pivot2 = pivot2.where(count2 >= 5).dropna(how='all', axis=0).dropna(how='all', axis=1)
pivot2.index = [injury_type_labels.get(int(i), str(int(i))) for i in pivot2.index]
pivot2.columns = [age_labels.get(int(c), str(int(c))) for c in pivot2.columns]
sns.heatmap(pivot2 * 100, annot=True, fmt='.0f', cmap='YlOrRd', ax=axes[1],
            linewidths=0.5, cbar_kws={'label': '평균 위험 스코어 (%)'})
axes[1].set_title('상해종류 × 연령대\n평균 중증장해 위험 스코어', fontsize=12, fontweight='bold')

plt.tight_layout()
plt.savefig(f'{OUT_DIR}/fig9_high_risk_heatmaps.png', dpi=150, bbox_inches='tight')
plt.close()
print("  fig9 저장")

# ── 그림 10: 위험 스코어 분포 ──
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

for gv, gn, color in [(1, '남성', '#1976d2'), (2, '여성', '#e91e63')]:
    mask = risk_df['gender'] == gv
    axes[0].hist(risk_df.loc[mask, 'risk_score'], bins=30, alpha=0.6,
                 label=f'{gn} (n={mask.sum()})', color=color, density=True)
axes[0].set_title('성별 위험 스코어 분포', fontsize=12, fontweight='bold')
axes[0].set_xlabel('중증장해 위험 스코어')
axes[0].legend()

for (av, an), color in zip(age_labels.items(), ['#66bb6a', '#42a5f5', '#ffa726', '#ef5350']):
    mask = risk_df['age4'] == av
    if mask.sum() > 10:
        axes[1].hist(risk_df.loc[mask, 'risk_score'], bins=30, alpha=0.5,
                     label=f'{an} (n={mask.sum()})', color=color, density=True)
axes[1].set_title('연령대별 위험 스코어 분포', fontsize=12, fontweight='bold')
axes[1].set_xlabel('중증장해 위험 스코어')
axes[1].legend()

# 종사상지위별
for sv, sn in status_labels.items():
    mask = risk_df['C005001'] == sv
    if mask.sum() > 20:
        axes[2].hist(risk_df.loc[mask, 'risk_score'], bins=30, alpha=0.5,
                     label=f'{sn} (n={mask.sum()})', density=True)
axes[2].set_title('종사상지위별 위험 스코어 분포', fontsize=12, fontweight='bold')
axes[2].set_xlabel('중증장해 위험 스코어')
axes[2].legend()

plt.tight_layout()
plt.savefig(f'{OUT_DIR}/fig10_risk_score_distribution.png', dpi=150, bbox_inches='tight')
plt.close()
print("  fig10 저장")

# ── 그림 11: 상위/하위 위험군 프로파일 비교 ──
risk_df['risk_group'] = pd.qcut(risk_df['risk_score'], q=4, labels=['Low', 'Mid-Low', 'Mid-High', 'High'])

fig, axes = plt.subplots(2, 3, figsize=(18, 10))
profile_vars = [
    ('gender', '성별', {1: '남성', 2: '여성'}),
    ('age4', '연령대', age_labels),
    ('C005001', '종사상지위', status_labels),
    ('C007001', '일자리종류', {1: '정규직', 2: '기간제', 3: '파견', 4: '용역',
                              5: '특수고용', 6: '독립도급', 7: '가내', 8: '무급가족', 9: '기타'}),
    ('injurytype', '상해종류', injury_type_labels),
    ('C002002', '산업분류', industry_labels),
]

for idx, (col, title, label_map) in enumerate(profile_vars):
    ax = axes[idx // 3][idx % 3]
    if col not in risk_df.columns:
        continue
    temp = risk_df[risk_df[col] > 0]
    ct = pd.crosstab(temp['risk_group'], temp[col], normalize='index')
    ct.columns = [label_map.get(int(c), str(int(c))) for c in ct.columns]
    if len(ct.columns) > 8:
        top_cats = ct.loc['High'].sort_values(ascending=False).head(8).index
        ct = ct[top_cats]
    ct.loc[['Low', 'High']].T.plot(kind='barh', ax=ax, width=0.7)
    ax.set_title(f'{title}: Low vs High 위험군', fontsize=11, fontweight='bold')
    ax.set_xlabel('비율')
    ax.legend(title='위험군', fontsize=8)

plt.suptitle('상위 25% vs 하위 25% 위험군 프로파일 비교', fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(f'{OUT_DIR}/fig11_risk_group_profile.png', dpi=150, bbox_inches='tight')
plt.close()
print("  fig11 저장")

# ============================================================
# 결과 저장
# ============================================================
results = {
    'data': {
        'n_samples': int(len(X)),
        'n_features': int(X.shape[1]),
        'severe_rate': float(y.mean()),
        'n_severe': int(n_pos),
        'excluded_proxy_vars': ['con16(요양기간)', 'G001001(건강회복)', 'G002001(통증횟수)',
                                'G003001(통증방해)', 'G005001(현재건강)', 'B003001(의료기관선정)',
                                'B007001(의사설명)', 'B008001(치료적정)'],
    },
    'model_performance': {
        'xgboost_mean_auc': float(mean_xgb_auc),
        'xgboost_mean_ap': float(mean_xgb_ap),
        'logistic_mean_auc': float(np.mean(lr_scores)),
        'xgboost_improvement': float(mean_xgb_auc - np.mean(lr_scores)),
    },
    'top_features': [
        {'rank': i+1, 'name': name, 'col': col, 'mean_abs_shap': float(val)}
        for i, (col, name, val) in enumerate(top_features)
    ],
    'risk_group_severe_rate': {
        group: float(risk_df.loc[risk_df['risk_group'] == group, 'severe_disability'].mean())
        for group in ['Low', 'Mid-Low', 'Mid-High', 'High']
    },
}

with open(f'{OUT_DIR}/analysis_results.json', 'w', encoding='utf-8') as f:
    json.dump(results, f, ensure_ascii=False, indent=2, default=str)

print(f"\n결과 저장: {OUT_DIR}/analysis_results.json")
print("\n위험군별 실제 중증장해율:")
for group, rate in results['risk_group_severe_rate'].items():
    print(f"  {group}: {rate:.1%}")
print(f"\n모델: XGBoost AUC={mean_xgb_auc:.4f} (LR: {np.mean(lr_scores):.4f})")
print("완료!")
