"""
산재보험패널 분석 파이프라인
- 방향 A: 어떤 환경 조합이 장애를 악화시키는가 (환경 조합 중심)
- 방향 B: 같은 환경에서도 누가 더 취약한가 (개인 이질성 중심)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
import seaborn as sns
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, classification_report
from sklearn.preprocessing import LabelEncoder
import xgboost as xgb
import lightgbm as lgb
import shap
import warnings, os, json

warnings.filterwarnings('ignore')

# ── 한글 폰트 설정 ──
mpl.rcParams['font.family'] = 'Noto Serif CJK JP'
mpl.rcParams['axes.unicode_minus'] = False

OUT_DIR = 'results'
os.makedirs(OUT_DIR, exist_ok=True)

# ============================================================
# 1. 데이터 로딩 및 변수 선별
# ============================================================
print("=" * 60)
print("1단계: 데이터 로딩 및 변수 선별")
print("=" * 60)

df_raw = pd.read_stata('pswci2_05_long.dta', convert_categoricals=False)
print(f"원본: {df_raw.shape}")

# wave=1 (1차 조사, 재해 직후) 기준으로 시간불변 + 재해사업장 정보 활용
# → 재해 시점의 환경 정보가 가장 풍부
df = df_raw[df_raw['wave'] == 1].copy()
print(f"Wave 1 (재해 직후): {df.shape}")

# ── 결과변수: 장해등급 ──
# disa2: 1=장해 없음/경미, 2=장해 있음
# disa6: 1(가장 중증)~6(장해 없음)
# → 이진 분류: 중증 장해 (disa6 1-3) vs 경미/없음 (disa6 4-6)
df['severe_disability'] = (df['disa6'] <= 3).astype(int)
print(f"\n결과변수 분포 (severe_disability):")
print(df['severe_disability'].value_counts())
print(f"중증 비율: {df['severe_disability'].mean():.1%}")

# ── 설명변수 선별 ──
# 개인특성 (시간불변)
person_vars = {
    'gender': '성별',
    'age4': '연령대',
    'edu': '최종학력',
    'accident': '재해유형',
    'injurytype': '상해종류',
    'injurypart': '상해부위',
    'con16': '요양기간',
}

# 재해사업장 환경 (C section, wave 1에만 존재)
workplace_vars = {
    'C001001': '입사연도',
    'C001002': '입사월',
    'C002002': '산업분류',
    'C003002': '직업분류',
    'C004001': '특수고용여부',
    'C005001': '종사상지위',
    'C006001': '근로시간형태',
    'C007001': '일자리종류',
    'C008001': '주로일한장소',
    'C009001': '교대제여부',
    'C009002': '교대제형태',
    'C010001': '주40시간근로',
    'C011001': '노동조합유무',
    'C011002': '노동조합가입',
    'C012001': '법정퇴직금제공',
    'C012003': '누진퇴직금제공',
    'C012005': '유급휴가제공',
}

# 건강 관련 (wave 1)
health_vars = {
    'G001001': '건강회복정도',
    'G002001': '통증횟수',
    'G003001': '통증방해정도',
    'G005001': '현재건강상태',
}

# 산재/보험 관련
accident_vars = {
    'B001001': '응급처치여부',
    'B002006': '이송소요시간',
    'B003001': '의료기관선정방법',
    'B004001': '수술여부',
    'B007001': '의사설명여부',
    'B008001': '치료기간적정여부',
}

all_feature_vars = {**person_vars, **workplace_vars, **health_vars, **accident_vars}
feature_cols = list(all_feature_vars.keys())

# 사용 가능 변수 필터링
available_cols = [c for c in feature_cols if c in df.columns and df[c].notna().sum() > 500]
print(f"\n선별된 설명변수: {len(available_cols)}개 (결측 500개 미만 제외)")

for c in available_cols:
    n_valid = df[c].notna().sum()
    n_unique = df[c].nunique()
    label = all_feature_vars.get(c, c)
    print(f"  {c} ({label}): {n_valid} valid, {n_unique} unique")

# ── 분석용 DataFrame 구성 ──
target = 'severe_disability'
df_analysis = df[available_cols + [target, 'pid']].copy()

# 결측 제거 (target이 있는 행만)
df_analysis = df_analysis.dropna(subset=[target])
print(f"\n분석 데이터: {df_analysis.shape}")

# 범주형 변수 처리
cat_cols = [c for c in available_cols if df_analysis[c].nunique() < 20]
num_cols = [c for c in available_cols if c not in cat_cols]

print(f"범주형: {len(cat_cols)}, 수치형: {len(num_cols)}")

# 결측치: -1로 대체 (트리 모델은 결측 처리 가능하지만 명시적으로)
for c in available_cols:
    df_analysis[c] = df_analysis[c].fillna(-1)

X = df_analysis[available_cols]
y = df_analysis[target]
groups = df_analysis['pid']

print(f"\nX: {X.shape}, y 분포: {y.value_counts().to_dict()}")

# ============================================================
# 2. EDA 시각화
# ============================================================
print("\n" + "=" * 60)
print("2단계: EDA 시각화")
print("=" * 60)

# ── 그림 1: 장해등급 분포 ──
fig, axes = plt.subplots(1, 3, figsize=(16, 5))

# disa6 분포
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

# 성별 × 중증장해
gender_disa = pd.crosstab(df['gender'], df['severe_disability'], normalize='index')
gender_labels = {1: '남성', 2: '여성'}
gender_disa.index = [gender_labels.get(g, str(g)) for g in gender_disa.index]
gender_disa.columns = ['경미/없음', '중증장해']
gender_disa.plot(kind='bar', ax=axes[1], color=['#42a5f5', '#ef5350'], rot=0)
axes[1].set_title('성별 × 중증장해 비율', fontsize=14, fontweight='bold')
axes[1].set_ylabel('비율')
axes[1].legend(loc='upper right')

# 연령대 × 중증장해
age_disa = pd.crosstab(df['age4'], df['severe_disability'], normalize='index')
age_labels = {1: '30대이하', 2: '40대', 3: '50대', 4: '60대이상'}
age_disa.index = [age_labels.get(a, str(a)) for a in age_disa.index]
age_disa.columns = ['경미/없음', '중증장해']
age_disa.plot(kind='bar', ax=axes[2], color=['#42a5f5', '#ef5350'], rot=0)
axes[2].set_title('연령대 × 중증장해 비율', fontsize=14, fontweight='bold')
axes[2].set_ylabel('비율')
axes[2].legend(loc='upper right')

plt.tight_layout()
plt.savefig(f'{OUT_DIR}/fig1_disability_distribution.png', dpi=150, bbox_inches='tight')
plt.close()
print("  fig1_disability_distribution.png 저장")

# ── 그림 2: 재해사업장 환경별 중증장해율 ──
fig, axes = plt.subplots(2, 3, figsize=(18, 10))

env_plots = [
    ('C005001', '종사상지위', {1: '상용직', 2: '임시직', 3: '일용직', 4: '자영업'}),
    ('C007001', '일자리종류', {1: '정규직', 2: '기간제', 3: '파견', 4: '용역', 5: '특수고용', 6: '독립도급', 7: '가내', 8: '무급가족', 9: '기타'}),
    ('con16', '요양기간', {1: '3개월미만', 2: '3-6개월', 3: '6-12개월', 4: '1-2년', 5: '2-3년', 6: '3년이상'}),
    ('C009001', '교대제여부', {1: '예', 2: '아니오'}),
    ('C010001', '주40시간근로', {1: '예', 2: '아니오'}),
    ('C011001', '노동조합유무', {1: '있음', 2: '없음', 3: '모름'}),
]

for idx, (col, title, label_map) in enumerate(env_plots):
    ax = axes[idx // 3][idx % 3]
    if col in df.columns:
        temp = df.dropna(subset=[col, 'severe_disability'])
        grouped = temp.groupby(col)['severe_disability'].agg(['mean', 'count'])
        grouped = grouped[grouped['count'] >= 20]  # 최소 20명 이상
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
print("  fig2_environment_disability_rate.png 저장")

# ── 그림 3: 상해종류 × 상해부위 히트맵 ──
injury_type_labels = {1: '골절', 2: '탈구', 3: '염좌/인대', 4: '타박/좌상',
                       5: '절단', 6: '손상/열상', 7: '화상', 8: '요통/디스크',
                       9: '이물', 10: '동상', 11: '중독', 12: '기타부상',
                       13: '질병', 14: '정신질환'}
injury_part_labels = {1: '눈', 2: '귀', 3: '코/인후', 4: '치아', 5: '안면',
                       6: '머리/목', 7: '허리/등', 8: '가슴/배', 9: '팔/어깨',
                       10: '손/손가락', 11: '다리/엉덩이', 12: '발/발가락',
                       13: '내장', 14: '신경', 15: '피부', 16: '전신',
                       17: '외부장해', 18: '비뇨생식', 19: '정신', 20: '기타', 21: '해당없음'}

temp = df.dropna(subset=['injurytype', 'injurypart', 'severe_disability'])
pivot = temp.pivot_table(values='severe_disability', index='injurytype', columns='injurypart', aggfunc='mean')
# 데이터 충분한 것만
count_pivot = temp.pivot_table(values='severe_disability', index='injurytype', columns='injurypart', aggfunc='count')
pivot = pivot.where(count_pivot >= 10)
pivot = pivot.dropna(how='all', axis=0).dropna(how='all', axis=1)

pivot.index = [injury_type_labels.get(int(i), str(int(i))) for i in pivot.index]
pivot.columns = [injury_part_labels.get(int(c), str(int(c))) for c in pivot.columns]

fig, ax = plt.subplots(figsize=(14, 8))
sns.heatmap(pivot * 100, annot=True, fmt='.0f', cmap='YlOrRd', ax=ax,
            cbar_kws={'label': '중증장해율 (%)'}, linewidths=0.5)
ax.set_title('상해종류 × 상해부위별 중증장해율 (%)', fontsize=14, fontweight='bold')
ax.set_xlabel('상해부위')
ax.set_ylabel('상해종류')
plt.tight_layout()
plt.savefig(f'{OUT_DIR}/fig3_injury_heatmap.png', dpi=150, bbox_inches='tight')
plt.close()
print("  fig3_injury_heatmap.png 저장")

# ============================================================
# 3. XGBoost 모델링
# ============================================================
print("\n" + "=" * 60)
print("3단계: XGBoost 모델링")
print("=" * 60)

# class weight 계산
n_pos = y.sum()
n_neg = len(y) - n_pos
scale_pos_weight = n_neg / n_pos if n_pos > 0 else 1
print(f"scale_pos_weight: {scale_pos_weight:.2f}")

# StratifiedGroupKFold (pid 기준)
sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
oof_preds = np.zeros(len(X))
oof_labels = np.zeros(len(X))
fold_scores = []
models = []

for fold, (train_idx, val_idx) in enumerate(sgkf.split(X, y, groups)):
    X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
    y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

    model = xgb.XGBClassifier(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        random_state=42,
        eval_metric='logloss',
        early_stopping_rounds=30,
        verbosity=0,
    )
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    models.append(model)

    preds = model.predict_proba(X_val)[:, 1]
    oof_preds[val_idx] = preds
    oof_labels[val_idx] = y_val.values

    auc = roc_auc_score(y_val, preds)
    ap = average_precision_score(y_val, preds)
    fold_scores.append({'fold': fold, 'auc': auc, 'ap': ap})
    print(f"  Fold {fold}: AUC={auc:.4f}, AP={ap:.4f}")

mean_auc = np.mean([s['auc'] for s in fold_scores])
mean_ap = np.mean([s['ap'] for s in fold_scores])
print(f"\n  Mean AUC: {mean_auc:.4f}")
print(f"  Mean AP:  {mean_ap:.4f}")

# 로지스틱 회귀 기준선
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

lr_preds = np.zeros(len(X))
lr_scores = []
for fold, (train_idx, val_idx) in enumerate(sgkf.split(X, y, groups)):
    X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
    y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

    pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('lr', LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42))
    ])
    pipe.fit(X_train, y_train)
    preds = pipe.predict_proba(X_val)[:, 1]
    lr_preds[val_idx] = preds
    auc = roc_auc_score(y_val, preds)
    lr_scores.append(auc)

print(f"\n  Logistic Regression baseline AUC: {np.mean(lr_scores):.4f}")
print(f"  XGBoost improvement: +{mean_auc - np.mean(lr_scores):.4f}")

# ============================================================
# 4. SHAP 분석
# ============================================================
print("\n" + "=" * 60)
print("4단계: SHAP 분석")
print("=" * 60)

# 전체 데이터로 최종 모델 학습
final_model = xgb.XGBClassifier(
    n_estimators=300,
    max_depth=5,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=scale_pos_weight,
    random_state=42,
    eval_metric='logloss',
    verbosity=0,
)
final_model.fit(X, y)

# LightGBM은 SHAP 호환 문제가 적음
lgb_model = lgb.LGBMClassifier(
    n_estimators=300,
    max_depth=5,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=scale_pos_weight,
    random_state=42,
    verbosity=-1,
)
lgb_model.fit(X, y)

explainer = shap.TreeExplainer(lgb_model)
shap_values_all = explainer.shap_values(X)
# LightGBM binary: returns list of [class0, class1] or single array
if isinstance(shap_values_all, list):
    shap_values = shap_values_all[1]  # class 1 (중증장해)
else:
    shap_values = shap_values_all
print(f"  SHAP values shape: {shap_values.shape}")

# 변수명을 한글로 매핑
feature_name_map = all_feature_vars
X_display = X.rename(columns=feature_name_map)

# ── 그림 4: SHAP Summary Plot (방향 A 핵심) ──
fig, ax = plt.subplots(figsize=(12, 10))
shap.summary_plot(shap_values, X_display, max_display=20, show=False)
plt.title('중증장해 예측 변수 중요도 (SHAP)', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{OUT_DIR}/fig4_shap_summary.png', dpi=150, bbox_inches='tight')
plt.close()
print("  fig4_shap_summary.png 저장")

# ── 그림 5: SHAP Bar Plot ──
fig, ax = plt.subplots(figsize=(10, 8))
shap.summary_plot(shap_values, X_display, plot_type='bar', max_display=15, show=False)
plt.title('평균 SHAP 값 (변수 중요도)', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{OUT_DIR}/fig5_shap_bar.png', dpi=150, bbox_inches='tight')
plt.close()
print("  fig5_shap_bar.png 저장")

# ── 그림 6: SHAP Interaction - 상위 변수 조합 (방향 A 핵심) ──
print("  SHAP interaction values 계산 중...")
shap_interaction = explainer.shap_interaction_values(X)
if isinstance(shap_interaction, list):
    shap_interaction = shap_interaction[1]  # class 1

# 상호작용 크기 계산
n_features = X.shape[1]
interaction_strength = np.zeros((n_features, n_features))
for i in range(n_features):
    for j in range(n_features):
        if i != j:
            interaction_strength[i, j] = np.mean(np.abs(shap_interaction[:, i, j]))

# 상위 10개 상호작용
upper = np.triu(interaction_strength, k=1)
top_interactions = []
for _ in range(10):
    idx = np.unravel_index(np.argmax(upper), upper.shape)
    val = upper[idx]
    if val == 0:
        break
    f1, f2 = available_cols[idx[0]], available_cols[idx[1]]
    top_interactions.append({
        'var1': feature_name_map.get(f1, f1),
        'var2': feature_name_map.get(f2, f2),
        'var1_raw': f1,
        'var2_raw': f2,
        'strength': val,
    })
    upper[idx] = 0

print("\n  상위 상호작용 조합:")
for i, inter in enumerate(top_interactions):
    print(f"    {i+1}. {inter['var1']} × {inter['var2']}: {inter['strength']:.4f}")

# 상위 3개 상호작용 SHAP dependence plot
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for idx, inter in enumerate(top_interactions[:3]):
    ax = axes[idx]
    shap.dependence_plot(
        inter['var1_raw'], shap_values, X,
        interaction_index=inter['var2_raw'],
        ax=ax, show=False
    )
    ax.set_xlabel(inter['var1'])
    ax.set_title(f"{inter['var1']} × {inter['var2']}", fontsize=11, fontweight='bold')

plt.suptitle('주요 변수 상호작용 (SHAP Dependence)', fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(f'{OUT_DIR}/fig6_shap_interactions.png', dpi=150, bbox_inches='tight')
plt.close()
print("  fig6_shap_interactions.png 저장")

# ============================================================
# 5. 방향 B: 개인 특성별 조건부 분석
# ============================================================
print("\n" + "=" * 60)
print("5단계: 개인 이질성 분석 (방향 B)")
print("=" * 60)

# ── 그림 7: 성별 × 연령대별 SHAP 프로파일 비교 ──
shap_df = pd.DataFrame(shap_values, columns=available_cols)
shap_df['gender'] = df_analysis['gender'].values
shap_df['age4'] = df_analysis['age4'].values

# 성별별 평균 SHAP 값 비교
fig, axes = plt.subplots(1, 2, figsize=(16, 8))

for ax_idx, (gender_val, gender_name) in enumerate([(1, '남성'), (2, '여성')]):
    mask = shap_df['gender'] == gender_val
    if mask.sum() < 10:
        continue
    mean_shap = shap_df.loc[mask, available_cols].abs().mean().sort_values(ascending=True)
    top15 = mean_shap.tail(15)
    labels = [feature_name_map.get(c, c) for c in top15.index]
    axes[ax_idx].barh(labels, top15.values, color='#1976d2' if gender_val == 1 else '#e91e63')
    axes[ax_idx].set_title(f'{gender_name} - 중요 변수 Top 15', fontsize=13, fontweight='bold')
    axes[ax_idx].set_xlabel('평균 |SHAP|')

plt.suptitle('성별에 따른 중증장해 위험 요인 차이', fontsize=15, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{OUT_DIR}/fig7_gender_shap_profile.png', dpi=150, bbox_inches='tight')
plt.close()
print("  fig7_gender_shap_profile.png 저장")

# ── 그림 8: 연령대별 환경 변수 SHAP 비교 ──
env_cols_for_comp = [c for c in available_cols if c.startswith('C') or c == 'con16']
age_labels = {1: '30대이하', 2: '40대', 3: '50대', 4: '60대이상'}

fig, ax = plt.subplots(figsize=(14, 8))
age_shap_data = {}
for age_val, age_name in age_labels.items():
    mask = shap_df['age4'] == age_val
    if mask.sum() < 20:
        continue
    mean_shap = shap_df.loc[mask, env_cols_for_comp].abs().mean()
    age_shap_data[age_name] = mean_shap

age_shap_df = pd.DataFrame(age_shap_data)
age_shap_df.index = [feature_name_map.get(c, c) for c in age_shap_df.index]
# 상위 10개만
top_env = age_shap_df.mean(axis=1).sort_values(ascending=False).head(10).index
age_shap_df.loc[top_env].plot(kind='barh', ax=ax, width=0.7)
ax.set_title('연령대별 사업장 환경 요인의 중요도 차이', fontsize=14, fontweight='bold')
ax.set_xlabel('평균 |SHAP|')
ax.legend(title='연령대')
plt.tight_layout()
plt.savefig(f'{OUT_DIR}/fig8_age_environment_shap.png', dpi=150, bbox_inches='tight')
plt.close()
print("  fig8_age_environment_shap.png 저장")

# ── 그림 9: 고위험 조합 시각화 (방향 A+B 통합) ──
# 가장 강한 상호작용 2개에 대해 scatter
if len(top_interactions) >= 2:
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    for idx, inter in enumerate(top_interactions[:2]):
        ax = axes[idx]
        v1, v2 = inter['var1_raw'], inter['var2_raw']
        temp = df_analysis[[v1, v2, target]].dropna()

        # 위험군 스코어
        temp['risk_score'] = lgb_model.predict_proba(X.loc[temp.index])[:, 1]

        scatter = ax.scatter(temp[v1], temp[v2], c=temp['risk_score'],
                            cmap='RdYlGn_r', alpha=0.5, s=15)
        plt.colorbar(scatter, ax=ax, label='중증장해 위험 스코어')
        ax.set_xlabel(inter['var1'])
        ax.set_ylabel(inter['var2'])
        ax.set_title(f'고위험 조합: {inter["var1"]} × {inter["var2"]}',
                     fontsize=12, fontweight='bold')

    plt.suptitle('변수 조합별 중증장해 위험 스코어', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(f'{OUT_DIR}/fig9_high_risk_combinations.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  fig9_high_risk_combinations.png 저장")

# ── 그림 10: 위험 스코어 분포 by 하위집단 ──
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

risk_df = df_analysis.copy()
risk_df['risk_score'] = lgb_model.predict_proba(X)[:, 1]

# 성별
for gender_val, gender_name, color in [(1, '남성', '#1976d2'), (2, '여성', '#e91e63')]:
    mask = risk_df['gender'] == gender_val
    axes[0].hist(risk_df.loc[mask, 'risk_score'], bins=30, alpha=0.6,
                 label=gender_name, color=color, density=True)
axes[0].set_title('성별 위험 스코어 분포', fontsize=12, fontweight='bold')
axes[0].set_xlabel('중증장해 위험 스코어')
axes[0].legend()

# 연령대
for age_val, age_name in age_labels.items():
    mask = risk_df['age4'] == age_val
    if mask.sum() > 10:
        axes[1].hist(risk_df.loc[mask, 'risk_score'], bins=30, alpha=0.5,
                     label=age_name, density=True)
axes[1].set_title('연령대별 위험 스코어 분포', fontsize=12, fontweight='bold')
axes[1].set_xlabel('중증장해 위험 스코어')
axes[1].legend()

# 요양기간
con_labels = {1: '3개월미만', 2: '3-6개월', 3: '6-12개월', 4: '1-2년', 5: '2-3년', 6: '3년이상'}
for con_val, con_name in con_labels.items():
    mask = risk_df['con16'] == con_val
    if mask.sum() > 10:
        axes[2].hist(risk_df.loc[mask, 'risk_score'], bins=30, alpha=0.5,
                     label=con_name, density=True)
axes[2].set_title('요양기간별 위험 스코어 분포', fontsize=12, fontweight='bold')
axes[2].set_xlabel('중증장해 위험 스코어')
axes[2].legend(fontsize=8)

plt.tight_layout()
plt.savefig(f'{OUT_DIR}/fig10_risk_score_distribution.png', dpi=150, bbox_inches='tight')
plt.close()
print("  fig10_risk_score_distribution.png 저장")

# ============================================================
# 결과 저장
# ============================================================
results = {
    'data': {
        'n_samples': len(X),
        'n_features': X.shape[1],
        'severe_rate': float(y.mean()),
    },
    'model_performance': {
        'xgboost_mean_auc': float(mean_auc),
        'xgboost_mean_ap': float(mean_ap),
        'logistic_mean_auc': float(np.mean(lr_scores)),
        'fold_scores': fold_scores,
    },
    'top_interactions': top_interactions,
    'feature_importance': {
        feature_name_map.get(c, c): float(v)
        for c, v in zip(available_cols, np.abs(shap_values).mean(axis=0))
    },
}

with open(f'{OUT_DIR}/analysis_results.json', 'w', encoding='utf-8') as f:
    json.dump(results, f, ensure_ascii=False, indent=2, default=str)
print(f"\n결과 저장: {OUT_DIR}/analysis_results.json")

print("\n" + "=" * 60)
print("분석 완료!")
print(f"생성된 시각화: {OUT_DIR}/ 디렉토리 확인")
print("=" * 60)
PYEOF