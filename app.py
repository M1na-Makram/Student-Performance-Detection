import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    roc_curve, auc, precision_score, recall_score, f1_score
)
from sklearn.preprocessing import label_binarize
import os
import json
import time
from datetime import datetime

# ── Arabic ──
def to_arabic_numerals(value: str) -> str:
    return str(value).translate(str.maketrans('0123456789', '٠١٢٣٤٥٦٧٨٩'))

def format_time_arabic(dt_str: str) -> str:
    return to_arabic_numerals(dt_str)

def nfmt(val, lang_code):
    s = str(val)
    if lang_code == 'Arabic':
        s = s.replace(',', '٬')
        s = to_arabic_numerals(s)
        if '%' in s:
            s = '٪' + s.replace('%', '')
    return s

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="EduPredict AI",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────
# GLOBAL CSS — dark academic luxury theme
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@400;700;900&family=DM+Sans:wght@300;400;500;600&family=DM+Mono:wght@400;500&display=swap');

:root {
  --bg-deep:    #0d0f14;
  --bg-card:    #131720;
  --bg-glass:   rgba(255,255,255,0.04);
  --border:     rgba(255,255,255,0.08);
  --gold:       #c9a84c;
  --gold-light: #e8c97a;
  --teal:       #3ecfcf;
  --rose:       #e06b8b;
  --text-pri:   #f0eadc;
  --text-sec:   #8b8fa8;
  --pass-green: #3ecf8e;
  --fail-red:   #e06b6b;
  --radius:     14px;
}

/* ── Base ── */
html, body, [data-testid="stAppViewContainer"] {
  background: var(--bg-deep) !important;
  font-family: 'DM Sans', sans-serif;
  color: var(--text-pri);
}

[data-testid="stSidebar"] {
  background: #0a0c10 !important;
  border-right: 1px solid var(--border);
}

/* hide default header */
[data-testid="stHeader"] { display: none; }
footer { display: none !important; }

/* ── Custom header banner ── */
.hero-banner {
  background: linear-gradient(135deg, #0d0f14 0%, #1a1f2e 40%, #0f1620 100%);
  border: 1px solid var(--border);
  border-bottom: 2px solid var(--gold);
  border-radius: 0 0 var(--radius) var(--radius);
  padding: 2.4rem 3rem 2rem;
  margin-bottom: 2rem;
  position: relative;
  overflow: hidden;
}
.hero-banner::before {
  content: '';
  position: absolute;
  top: -60px; right: -60px;
  width: 260px; height: 260px;
  background: radial-gradient(circle, rgba(201,168,76,0.12), transparent 70%);
  border-radius: 50%;
}
.hero-banner::after {
  content: '';
  position: absolute;
  bottom: -80px; left: 20%;
  width: 320px; height: 140px;
  background: radial-gradient(ellipse, rgba(62,207,207,0.06), transparent 70%);
}
.hero-title {
  font-family: 'Playfair Display', serif;
  font-size: 2.6rem;
  font-weight: 900;
  color: var(--text-pri);
  letter-spacing: -0.5px;
  line-height: 1.15;
  margin: 0 0 0.5rem;
}
.hero-title span { color: var(--gold); }
.hero-sub {
  font-size: 1rem;
  color: var(--text-sec);
  font-weight: 300;
  letter-spacing: 0.3px;
  max-width: 580px;
}
.hero-badge {
  display: inline-block;
  padding: 3px 12px;
  background: rgba(201,168,76,0.12);
  border: 1px solid rgba(201,168,76,0.3);
  border-radius: 20px;
  font-size: 0.72rem;
  color: var(--gold-light);
  font-family: 'DM Mono', monospace;
  letter-spacing: 1px;
  text-transform: uppercase;
  margin-bottom: 0.9rem;
}

/* ── Metric cards ── */
.metric-row { display: flex; gap: 1rem; margin-bottom: 1.6rem; flex-wrap: wrap; }
.metric-card {
  flex: 1; min-width: 150px;
  background: var(--bg-card);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 1.2rem 1.4rem;
  position: relative;
  overflow: hidden;
  transition: border-color .2s;
}
.metric-card:hover { border-color: rgba(201,168,76,0.4); }
.metric-card::before {
  content: '';
  position: absolute;
  top: 0; left: 0; right: 0;
  height: 2px;
}
.metric-card.gold::before { background: linear-gradient(90deg, var(--gold), transparent); }
.metric-card.teal::before { background: linear-gradient(90deg, var(--teal), transparent); }
.metric-card.rose::before { background: linear-gradient(90deg, var(--rose), transparent); }
.metric-card.green::before { background: linear-gradient(90deg, var(--pass-green), transparent); }
.metric-label {
  font-size: 0.72rem; color: var(--text-sec);
  text-transform: uppercase; letter-spacing: 1px;
  font-family: 'DM Mono', monospace; margin-bottom: 0.3rem;
}
.metric-value {
  font-family: 'Playfair Display', serif;
  font-size: 2rem; font-weight: 700;
  color: var(--text-pri); line-height: 1;
}
.metric-value.gold  { color: var(--gold-light); }
.metric-value.teal  { color: var(--teal); }
.metric-value.rose  { color: var(--rose); }
.metric-value.green { color: var(--pass-green); }
.metric-sub { font-size: 0.78rem; color: var(--text-sec); margin-top: 0.3rem; }

/* ── Section titles ── */
.section-title {
  font-family: 'Playfair Display', serif;
  font-size: 1.5rem; font-weight: 700;
  color: var(--text-pri);
  border-left: 3px solid var(--gold);
  padding-left: 0.8rem;
  margin: 2rem 0 1.2rem;
}

/* ── Cards ── */
.card {
  background: var(--bg-card);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 1.6rem;
  margin-bottom: 1.2rem;
}

/* ── Progress bars ── */
.progress-wrap { margin-bottom: 0.85rem; }
.progress-label {
  display: flex; justify-content: space-between;
  font-size: 0.82rem; color: var(--text-sec);
  margin-bottom: 0.3rem;
}
.progress-label span:last-child { color: var(--text-pri); font-weight: 500; }
.progress-track {
  height: 6px; background: rgba(255,255,255,0.06);
  border-radius: 4px; overflow: hidden;
}
.progress-fill {
  height: 100%; border-radius: 4px;
  transition: width 1s cubic-bezier(.4,0,.2,1);
}

/* ── Risk gauge ── */
.risk-gauge {
  text-align: center; padding: 1.4rem;
  background: var(--bg-card); border: 1px solid var(--border);
  border-radius: var(--radius); margin-bottom: 1.2rem;
}
.risk-score {
  font-family: 'Playfair Display', serif;
  font-size: 4rem; font-weight: 900;
  line-height: 1;
}
.risk-label { font-size: 0.85rem; color: var(--text-sec); margin-top: 0.4rem; letter-spacing: 1px; text-transform: uppercase; }

/* ── Result banner ── */
.result-pass {
  background: linear-gradient(135deg, rgba(62,207,142,0.12), rgba(62,207,142,0.04));
  border: 1px solid rgba(62,207,142,0.35);
  border-radius: var(--radius); padding: 1.8rem 2rem; text-align: center;
}
.result-fail {
  background: linear-gradient(135deg, rgba(224,107,107,0.12), rgba(224,107,107,0.04));
  border: 1px solid rgba(224,107,107,0.35);
  border-radius: var(--radius); padding: 1.8rem 2rem; text-align: center;
}
.result-icon { font-size: 3rem; line-height: 1; margin-bottom: 0.5rem; }
.result-text {
  font-family: 'Playfair Display', serif;
  font-size: 1.8rem; font-weight: 700; margin-bottom: 0.3rem;
}
.result-conf { font-size: 0.9rem; color: var(--text-sec); }

/* ── Warning boxes ── */
.warn-box {
  background: rgba(224,107,107,0.08);
  border: 1px solid rgba(224,107,107,0.25);
  border-left: 3px solid var(--rose);
  border-radius: 8px; padding: 0.75rem 1rem;
  font-size: 0.86rem; margin-bottom: 0.6rem;
  color: #f0c0c0;
}
.info-box {
  background: rgba(62,207,207,0.08);
  border: 1px solid rgba(62,207,207,0.2);
  border-left: 3px solid var(--teal);
  border-radius: 8px; padding: 0.75rem 1rem;
  font-size: 0.86rem; margin-bottom: 0.6rem;
  color: #b0ecec;
}
.success-box {
  background: rgba(62,207,142,0.08);
  border: 1px solid rgba(62,207,142,0.2);
  border-left: 3px solid var(--pass-green);
  border-radius: 8px; padding: 0.75rem 1rem;
  font-size: 0.86rem; margin-bottom: 0.6rem;
  color: #a0e8c0;
}

/* ── Table ── */
.styled-table {
  width: 100%; border-collapse: collapse;
  font-size: 0.85rem;
}
.styled-table th {
  background: rgba(201,168,76,0.1);
  color: var(--gold-light);
  padding: 0.6rem 0.9rem; text-align: left;
  font-family: 'DM Mono', monospace;
  font-size: 0.72rem; letter-spacing: 0.8px; text-transform: uppercase;
  border-bottom: 1px solid rgba(201,168,76,0.2);
}
.styled-table td {
  padding: 0.55rem 0.9rem; color: var(--text-pri);
  border-bottom: 1px solid var(--border);
}
.styled-table tr:last-child td { border-bottom: none; }
.styled-table tr:hover td { background: rgba(255,255,255,0.03); }

/* ── Tip cards ── */
.tip-card {
  background: var(--bg-glass);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 1rem 1.2rem;
  margin-bottom: 0.75rem;
  display: flex; align-items: flex-start; gap: 0.75rem;
}
.tip-icon { font-size: 1.3rem; flex-shrink: 0; margin-top: 1px; }
.tip-text { font-size: 0.85rem; color: var(--text-sec); line-height: 1.5; }
.tip-text strong { color: var(--text-pri); display: block; margin-bottom: 0.15rem; font-size: 0.88rem; }

/* ── History table ── */
.hist-row {
  display: flex; align-items: center; gap: 0.75rem;
  padding: 0.65rem 0.9rem;
  border-bottom: 1px solid var(--border);
  font-size: 0.83rem;
}
.hist-row:last-child { border-bottom: none; }
.hist-badge {
  padding: 2px 8px; border-radius: 12px;
  font-family: 'DM Mono', monospace;
  font-size: 0.7rem; font-weight: 500;
}
.hist-pass { background: rgba(62,207,142,0.15); color: var(--pass-green); border: 1px solid rgba(62,207,142,0.3); }
.hist-fail { background: rgba(224,107,107,0.15); color: var(--fail-red); border: 1px solid rgba(224,107,107,0.3); }

/* ── Sidebar ── */
.sidebar-logo {
  font-family: 'Playfair Display', serif;
  font-size: 1.3rem; font-weight: 700;
  color: var(--gold-light);
  padding: 1rem 0 0.3rem;
}
.sidebar-section {
  font-size: 0.68rem; text-transform: uppercase;
  letter-spacing: 1.2px; color: var(--text-sec);
  font-family: 'DM Mono', monospace;
  padding: 1.2rem 0 0.4rem;
}

/* ── Streamlit widget overrides ── */
[data-testid="stSlider"] > div > div > div { background: var(--gold) !important; }
div[data-baseweb="select"] > div { background: var(--bg-card) !important; border-color: var(--border) !important; color: var(--text-pri) !important; }
div[data-baseweb="tab-list"] { background: var(--bg-card) !important; border-radius: 10px; padding: 3px; border: 1px solid var(--border); }
button[data-baseweb="tab"] { color: var(--text-sec) !important; font-family: 'DM Sans', sans-serif !important; }
button[data-baseweb="tab"][aria-selected="true"] { background: rgba(201,168,76,0.15) !important; color: var(--gold-light) !important; border-radius: 8px; }
[data-testid="stButton"] button {
  background: linear-gradient(135deg, var(--gold), #a07828) !important;
  color: #0d0f14 !important; font-weight: 600 !important;
  border: none !important; border-radius: 10px !important;
  font-family: 'DM Sans', sans-serif !important;
  letter-spacing: 0.3px !important;
  transition: opacity .2s, transform .1s !important;
}
[data-testid="stButton"] button:hover { opacity: 0.9 !important; transform: translateY(-1px) !important; }
[data-testid="stMetric"] { background: var(--bg-card); border: 1px solid var(--border); border-radius: var(--radius); padding: 1rem; }

/* Dataframe */
[data-testid="stDataFrame"] { background: var(--bg-card); border-radius: var(--radius); border: 1px solid var(--border); }

/* RTL support */
.rtl { direction: rtl; text-align: right; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# TRANSLATIONS
# ─────────────────────────────────────────────
translations = {
    'English': {
        'title': 'EduPredict <span>AI</span>',
        'subtitle': 'Predict whether a student will pass or fail based on academic & personal features.',
        'badge': 'ML · Academic Intelligence',
        'nav_predict': '🔮 Predict',
        'nav_analytics': '📊 Analytics',
        'nav_compare': '⚖️ Compare Models',
        'nav_history': '📋 History',
        'dataset_title': 'Dataset Overview',
        'warn_missing': '⚠️ Missing values detected — handled automatically via imputation.',
        'accuracy': 'Model Accuracy',
        'predict_title': 'Predict Student Performance',
        'study_hours': 'Study Hours / Day',
        'attendance': 'Attendance Rate (%)',
        'previous_score': 'Previous Score (%)',
        'sleep_hours': 'Sleep Hours / Night',
        'extracurricular': 'Extracurricular Activities',
        'motivation': 'Motivation Level',
        'internet': 'Has Internet Access',
        'tutoring': 'Receives Tutoring',
        'yes': 'Yes', 'no': 'No',
        'btn_predict': '✦ Predict Performance',
        'result_pass': 'PASS',
        'result_fail': 'FAIL',
        'warn_attendance': '⚠️ Critical: Attendance below 60% — high failure risk.',
        'warn_study': '⚠️ Study hours under 2/day — improvement strongly recommended.',
        'warn_sleep': '⚠️ Insufficient sleep may impair cognitive performance.',
        'info_extracurricular': 'ℹ️ Extracurriculars can improve time management and focus.',
        'info_tutoring': '✅ Tutoring support is positively correlated with pass rates.',
        'model_used': 'Random Forest',
        'data_shape': 'Dataset Size',
        'data_desc': 'Training data sample — last 5 records shown.',
        'risk_title': 'Risk Score',
        'feature_imp': 'Feature Importance',
        'tips_title': '📚 Personalized Recommendations',
        'hist_title': 'Prediction History',
        'hist_empty': 'No predictions yet. Run your first prediction above.',
        'conf_label': 'Confidence',
        'metrics_title': 'Model Performance Metrics',
        'precision': 'Precision', 'recall': 'Recall', 'f1': 'F1-Score', 'cv': 'CV Accuracy',
        'model_selector': 'Select Classifier',
        'imputer_selector': 'Missing Value Strategy',
        'settings_title': '⚙️ Settings',
        'export_btn': '⬇️ Export History (CSV)',
        'clear_btn': '🗑 Clear History',
        'motivation_low': 'Low', 'motivation_med': 'Medium', 'motivation_high': 'High',
        'dataset_records': 'Dataset Records',
        'features_count': 'features',
        'pass_rate': 'Pass Rate',
        'in_training': 'in training data',
        'classifier_qual': 'classifier quality',
        'input_profile': 'Input Profile',
        'dist_summary': 'Distribution Summary',
        'pass_by_mot': 'Pass Rate by Motivation Level',
        'stat_feature': 'Feature',
        'stat_mean': 'Mean',
        'stat_std': 'Std',
        'stat_min': 'Min',
        'stat_max': 'Max',
        'passes_pred': 'Passes Predicted',
        'fails_pred': 'Fails Predicted',
        'session_total': 'Session Total',
    },
    'Arabic': {
        'title': 'تنبؤ <span>الأداء</span>',
        'subtitle': 'توقع ما إذا كان الطالب سينجح أم يرسب بناءً على ميزاته الأكاديمية والشخصية.',
        'badge': 'ذكاء أكاديمي · تعلم آلي',
        'nav_predict': '🔮 التنبؤ',
        'nav_analytics': '📊 التحليلات',
        'nav_compare': '⚖️ مقارنة النماذج',
        'nav_history': '📋 السجل',
        'dataset_title': 'نظرة عامة على البيانات',
        'warn_missing': '⚠️ قيم مفقودة — تمت معالجتها تلقائياً.',
        'accuracy': 'دقة النموذج',
        'predict_title': 'توقع أداء الطالب',
        'study_hours': 'ساعات الدراسة يومياً',
        'attendance': 'نسبة الحضور (%)',
        'previous_score': 'الدرجة السابقة (%)',
        'sleep_hours': 'ساعات النوم ليلاً',
        'extracurricular': 'الأنشطة اللامنهجية',
        'motivation': 'مستوى الدافعية',
        'internet': 'وصول للإنترنت',
        'tutoring': 'يتلقى دروساً خصوصية',
        'yes': 'نعم', 'no': 'لا',
        'btn_predict': '✦ توقع النتيجة',
        'result_pass': 'ناجح',
        'result_fail': 'راسب',
        'warn_attendance': '⚠️ حضور منخفض جداً — خطر رسوب مرتفع.',
        'warn_study': '⚠️ ساعات دراسة قليلة جداً — يُنصح بالتحسين.',
        'warn_sleep': '⚠️ قلة النوم قد تضعف الأداء المعرفي.',
        'info_extracurricular': 'ℹ️ الأنشطة اللامنهجية تُحسّن إدارة الوقت والتركيز.',
        'info_tutoring': '✅ الدروس الخصوصية مرتبطة إيجابياً بمعدلات النجاح.',
        'model_used': 'الغابة العشوائية',
        'data_shape': 'حجم مجموعة البيانات',
        'data_desc': 'عينة بيانات التدريب — آخر 5 سجلات.',
        'risk_title': 'مؤشر الخطر',
        'feature_imp': 'أهمية المتغيرات',
        'tips_title': '📚 توصيات شخصية',
        'hist_title': 'سجل التنبؤات',
        'hist_empty': 'لا توجد تنبؤات بعد.',
        'conf_label': 'نسبة الثقة',
        'metrics_title': 'مقاييس أداء النموذج',
        'precision': 'الدقة', 'recall': 'الاسترجاع', 'f1': 'F1', 'cv': 'دقة التحقق المتقاطع',
        'model_selector': 'اختيار نموذج التعلم الآلي',
        'imputer_selector': 'استراتيجية القيم المفقودة',
        'settings_title': '⚙️ الإعدادات',
        'export_btn': '⬇️ تصدير السجل (CSV)',
        'clear_btn': '🗑 مسح السجل',
        'motivation_low': 'منخفض', 'motivation_med': 'متوسط', 'motivation_high': 'مرتفع',
        'dataset_records': 'عدد السجلات',
        'features_count': 'متغيرات',
        'pass_rate': 'نسبة النجاح',
        'in_training': 'في بيانات التدريب',
        'classifier_qual': 'جودة المصنف',
        'input_profile': 'مدخلات الطالب',
        'dist_summary': 'ملخص التوزيع',
        'pass_by_mot': 'نسبة النجاح حسب مستوى الدافعية',
        'stat_feature': 'المتغير',
        'stat_mean': 'المتوسط',
        'stat_std': 'الانحراف',
        'stat_min': 'الأدنى',
        'stat_max': 'الأقصى',
        'passes_pred': 'التوقعات الناجحة',
        'fails_pred': 'التوقعات الراسبة',
        'session_total': 'إجمالي الجلسة',
    },
    'French': {
        'title': 'EduPredict <span>IA</span>',
        'subtitle': 'Prédisez si un étudiant réussira ou échouera selon ses caractéristiques académiques.',
        'badge': 'IA · Intelligence Académique',
        'nav_predict': '🔮 Prédire',
        'nav_analytics': '📊 Analytique',
        'nav_compare': '⚖️ Comparer',
        'nav_history': '📋 Historique',
        'dataset_title': 'Aperçu des données',
        'warn_missing': '⚠️ Valeurs manquantes détectées — traitées automatiquement.',
        'accuracy': 'Précision du modèle',
        'predict_title': 'Prédire la performance',
        'study_hours': "Heures d'étude / jour",
        'attendance': 'Présence (%)',
        'previous_score': 'Score précédent (%)',
        'sleep_hours': 'Heures de sommeil / nuit',
        'extracurricular': 'Activités parascolaires',
        'motivation': 'Niveau de motivation',
        'internet': 'Accès Internet',
        'tutoring': 'Soutien scolaire',
        'yes': 'Oui', 'no': 'Non',
        'btn_predict': '✦ Prédire le résultat',
        'result_pass': 'RÉUSSITE',
        'result_fail': 'ÉCHEC',
        'warn_attendance': '⚠️ Présence critique (< 60%) — risque élevé d\'échec.',
        'warn_study': '⚠️ Heures d\'étude insuffisantes — amélioration recommandée.',
        'warn_sleep': '⚠️ Sommeil insuffisant — peut altérer les performances cognitives.',
        'info_extracurricular': 'ℹ️ Les activités parascolaires améliorent la gestion du temps.',
        'info_tutoring': '✅ Le soutien scolaire est corrélé positivement avec la réussite.',
        'model_used': 'Forêt Aléatoire',
        'data_shape': 'Taille des données',
        'data_desc': 'Échantillon des données — 5 derniers enregistrements.',
        'risk_title': 'Score de risque',
        'feature_imp': 'Importance des variables',
        'tips_title': '📚 Recommandations personnalisées',
        'hist_title': "Historique des prédictions",
        'hist_empty': 'Aucune prédiction encore.',
        'conf_label': 'Confiance',
        'metrics_title': 'Métriques de performance',
        'precision': 'Précision', 'recall': 'Rappel', 'f1': 'F1', 'cv': 'Précision CV',
        'model_selector': 'Sélectionner le modèle',
        'imputer_selector': 'Stratégie valeurs manquantes',
        'settings_title': '⚙️ Paramètres',
        'export_btn': '⬇️ Exporter (CSV)',
        'clear_btn': '🗑 Effacer historique',
        'motivation_low': 'Faible', 'motivation_med': 'Moyen', 'motivation_high': 'Élevé',
        'dataset_records': 'Enregistrements',
        'features_count': 'variables',
        'pass_rate': 'Taux de réussite',
        'in_training': 'données d\'entraînement',
        'classifier_qual': 'qualité du classifieur',
        'input_profile': 'Profil d\'entrée',
        'dist_summary': 'Résumé de la distribution',
        'pass_by_mot': 'Taux de réussite par motivation',
        'stat_feature': 'Variable',
        'stat_mean': 'Moyenne',
        'stat_std': 'Écart-type',
        'stat_min': 'Min',
        'stat_max': 'Max',
        'passes_pred': 'Réussites Prédites',
        'fails_pred': 'Échecs Prédits',
        'session_total': 'Total Session',
    }
}

# ─────────────────────────────────────────────
# SESSION STATE
# ─────────────────────────────────────────────
if 'history' not in st.session_state:
    st.session_state.history = []
if 'model_choice' not in st.session_state:
    st.session_state.model_choice = 'Random Forest'
if 'imputer_choice' not in st.session_state:
    st.session_state.imputer_choice = 'Mean'

# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="sidebar-logo">🎓 EduPredict</div>', unsafe_allow_html=True)
    st.markdown('<div class="sidebar-section">Language</div>', unsafe_allow_html=True)
    lang = st.selectbox("", ['English', 'Arabic', 'French'], label_visibility="collapsed")
    t = translations[lang]

    st.markdown(f'<div class="sidebar-section">{t["settings_title"]}</div>', unsafe_allow_html=True)
    model_choice = st.selectbox(t['model_selector'], ['Random Forest', 'Gradient Boosting', 'Logistic Regression'])
    imputer_choice = st.selectbox(t['imputer_selector'], ['Mean', 'Median', 'KNN'])
    test_size = st.slider("Test Split (%)", 10, 40, 20, 5)

    st.markdown('<div class="sidebar-section">Navigation</div>', unsafe_allow_html=True)
    page = st.radio("", [t['nav_predict'], t['nav_analytics'], t['nav_compare'], t['nav_history']],
                    label_visibility="collapsed")

    if st.session_state.history:
        st.markdown("---")
        if st.button(t['export_btn'], use_container_width=True):
            hist_df = pd.DataFrame(st.session_state.history)
            csv_bytes = hist_df.to_csv(index=False).encode()
            st.download_button("Download", csv_bytes, "predictions.csv", "text/csv", use_container_width=True)
        if st.button(t['clear_btn'], use_container_width=True):
            st.session_state.history = []
            st.rerun()

# ── Arabic ──
@st.cache_data
def arabic_css() -> str:
    return """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Tajawal:wght@300;400;500;700&display=swap');

    body, .main, .block-container, [data-testid="stAppViewContainer"],
    .stSlider, .stRadio, .stSelectSlider, .stButton, .stMetric, .stDataFrame,
    .stAlert, .stSuccess, .stWarning, .stInfo, .stError, .stExpander, .stSidebar,
    [data-testid="stVerticalBlock"] {
        direction: rtl !important;
        text-align: right !important;
        font-family: 'Tajawal', 'Segoe UI', Tahoma, Arial, sans-serif !important;
    }

    p, span, div, li, a, label {
        letter-spacing: 0 !important;
        text-transform: none !important;
    }

    body, p, .tip-text {
        line-height: 1.9 !important;
    }

    .hero-title {
        font-family: 'Tajawal', 'Segoe UI', Tahoma, Arial, sans-serif !important;
        font-size: 2.2rem !important;
    }

    .metric-label, .section-label, .sidebar-section, .styled-table th {
        font-family: 'Tajawal', 'Segoe UI', Tahoma, Arial, sans-serif !important;
        letter-spacing: 0 !important;
    }

    .section-title, .warn-box, .info-box, .success-box {
        border-left: none !important;
        border-right: 3px solid;
    }
    .section-title { border-right-color: var(--gold) !important; padding-left: 0 !important; padding-right: 0.8rem !important; }
    .warn-box { border-right-color: var(--rose) !important; }
    .info-box { border-right-color: var(--teal) !important; }
    .success-box { border-right-color: var(--pass-green) !important; }

    .metric-card.gold::before { background: linear-gradient(270deg, var(--gold), transparent) !important; }
    .metric-card.teal::before { background: linear-gradient(270deg, var(--teal), transparent) !important; }
    .metric-card.rose::before { background: linear-gradient(270deg, var(--rose), transparent) !important; }
    .metric-card.green::before { background: linear-gradient(270deg, var(--pass-green), transparent) !important; }

    .metric-row, .hist-row {
        flex-direction: row-reverse !important;
    }

    .hero-banner::before {
        right: auto !important;
        left: -60px !important;
        transform: scaleX(-1);
    }
    .hero-banner::after {
        left: auto !important;
        right: 20% !important;
        transform: scaleX(-1);
    }

    /* Sliders and Forms */
    .stSlider label {
        text-align: right !important;
        direction: rtl !important;
    }
    .stSlider [data-testid="stSlider"] {
        transform: scaleX(-1);
    }
    .stSlider [data-testid="stTickBarMax"], .stSlider [data-testid="stTickBarMin"], .stSlider [data-testid="stThumbValue"] {
        transform: scaleX(-1);
    }
    .stRadio > div[role="radiogroup"] {
        flex-direction: column !important;
        align-items: flex-end !important;
    }
    .stRadio label[data-baseweb="radio"] {
        direction: rtl !important;
        justify-content: flex-start !important;
    }
    .stRadio label[data-baseweb="radio"] > div:first-child {
        margin-right: 0 !important;
        margin-left: 0.6rem !important;
    }
    .stSelectbox, .stMultiSelect {
        direction: rtl !important;
        text-align: right !important;
    }
    div[data-baseweb="select"] {
        direction: rtl !important;
    }
    div[data-baseweb="popover"] {
        direction: rtl !important;
        text-align: right !important;
    }
    .stSelectSlider {
        direction: rtl !important;
    }
    .stSelectSlider > div[data-testid="stSliderTickBar"] {
        flex-direction: row-reverse !important;
    }

    /* Sidebar */
    .sidebar-logo {
        font-family: 'Tajawal', 'Segoe UI', Tahoma, Arial, sans-serif !important;
        text-align: right !important;
    }
    [data-testid="stSidebarUserContent"] {
        padding-right: 1rem !important;
        padding-left: 0 !important;
    }
    [data-testid="stSidebar"] div[role="radiogroup"] label {
        padding-right: 1rem !important;
        padding-left: 0 !important;
        text-align: right !important;
    }
    </style>
    """

if lang == 'Arabic':
    st.markdown(arabic_css(), unsafe_allow_html=True)
    st.markdown('<div lang="ar" dir="rtl">', unsafe_allow_html=True)

# ─────────────────────────────────────────────
# DATA LOADING
# ─────────────────────────────────────────────
@st.cache_data
def generate_rich_data(n=1500):
    np.random.seed(42)
    study   = np.clip(np.random.normal(5, 2.5, n), 0, 15)
    attend  = np.clip(np.random.normal(75, 18, n), 0, 100)
    prev    = np.clip(np.random.normal(65, 18, n), 0, 100)
    sleep   = np.clip(np.random.normal(7, 1.5, n), 3, 12)
    extra   = np.random.randint(0, 2, n)
    motivat = np.random.randint(0, 3, n)   # 0=Low,1=Med,2=High
    internet= np.random.randint(0, 2, n)
    tutor   = np.random.randint(0, 2, n)

    score = (study*4 + attend*0.35 + prev*0.45 + sleep*1.5
             + extra*4 + motivat*5 + internet*3 + tutor*6
             + np.random.normal(0, 5, n))
    threshold = np.percentile(score, 35)
    pass_col = (score > threshold).astype(int)

    df = pd.DataFrame({
        'Study_Hours': study, 'Attendance': attend,
        'Previous_Score': prev, 'Sleep_Hours': sleep,
        'Extracurricular': extra, 'Motivation': motivat,
        'Internet': internet, 'Tutoring': tutor, 'Pass': pass_col
    })
    # inject ~5% missing
    for col in ['Study_Hours', 'Attendance', 'Previous_Score']:
        mask = np.random.random(n) < 0.05
        df.loc[mask, col] = np.nan
    return df

@st.cache_resource
def build_model(model_name, imputer_name, ts):
    df = generate_rich_data()
    X = df.drop('Pass', axis=1)
    y = df['Pass']

    if imputer_name == 'KNN':
        imp = KNNImputer(n_neighbors=5)
    elif imputer_name == 'Median':
        imp = SimpleImputer(strategy='median')
    else:
        imp = SimpleImputer(strategy='mean')

    Xi = imp.fit_transform(X)
    X_tr, X_te, y_tr, y_te = train_test_split(Xi, y, test_size=ts/100, random_state=42)

    if model_name == 'Gradient Boosting':
        clf = GradientBoostingClassifier(n_estimators=150, random_state=42)
    elif model_name == 'Logistic Regression':
        clf = LogisticRegression(max_iter=1000, random_state=42)
    else:
        clf = RandomForestClassifier(n_estimators=150, random_state=42)

    clf.fit(X_tr, y_tr)
    y_pred = clf.predict(X_te)
    proba  = clf.predict_proba(X_te)[:,1]

    acc  = accuracy_score(y_te, y_pred)
    prec = precision_score(y_te, y_pred)
    rec  = recall_score(y_te, y_pred)
    f1   = f1_score(y_te, y_pred)
    cv   = cross_val_score(clf, Xi, y, cv=5).mean()
    fpr, tpr, _ = roc_curve(y_te, proba)
    roc_auc = auc(fpr, tpr)

    feat_names = X.columns.tolist()
    if hasattr(clf, 'feature_importances_'):
        importances = clf.feature_importances_
    else:
        importances = np.abs(clf.coef_[0]) / np.abs(clf.coef_[0]).sum()

    return clf, imp, df, acc, prec, rec, f1, cv, roc_auc, feat_names, importances, fpr, tpr

# Load
with st.spinner("Initializing model..."):
    clf, imp, df, acc, prec, rec, f1_val, cv_acc, roc_auc, feat_names, importances, fpr, tpr = \
        build_model(model_choice, imputer_choice, test_size)

has_missing = df.isnull().values.any()

# ─────────────────────────────────────────────
# HERO BANNER
# ─────────────────────────────────────────────
st.markdown(f"""
<div class="hero-banner">
  <div class="hero-badge">{t['badge']}</div>
  <div class="hero-title">{t['title']}</div>
  <div class="hero-sub">{t['subtitle']}</div>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# TOP METRIC ROW
# ─────────────────────────────────────────────
pass_rate = int(df['Pass'].mean() * 100)
st.markdown(f"""
<div class="metric-row">
  <div class="metric-card gold">
    <div class="metric-label">{t['accuracy']}</div>
    <div class="metric-value gold">{nfmt(f"{acc*100:.1f}%", lang)}</div>
    <div class="metric-sub">{model_choice}</div>
  </div>
  <div class="metric-card teal">
    <div class="metric-label">{t['dataset_records']}</div>
    <div class="metric-value teal">{nfmt(f"{df.shape[0]:,}", lang)}</div>
    <div class="metric-sub">{nfmt(df.shape[1], lang)} {t['features_count']}</div>
  </div>
  <div class="metric-card green">
    <div class="metric-label">{t['pass_rate']}</div>
    <div class="metric-value green">{nfmt(f"{pass_rate}%", lang)}</div>
    <div class="metric-sub">{t['in_training']}</div>
  </div>
  <div class="metric-card rose">
    <div class="metric-label">ROC-AUC</div>
    <div class="metric-value rose">{nfmt(f"{roc_auc:.3f}", lang)}</div>
    <div class="metric-sub">{t['classifier_qual']}</div>
  </div>
</div>
""", unsafe_allow_html=True)

if has_missing:
    st.markdown(f'<div class="warn-box">{t["warn_missing"]}</div>', unsafe_allow_html=True)

# ═════════════════════════════════════════════
# PAGE: PREDICT
# ═════════════════════════════════════════════
if page == t['nav_predict']:
    st.markdown(f'<div class="section-title">{t["predict_title"]}</div>', unsafe_allow_html=True)

    col_form, col_result = st.columns([1.1, 0.9], gap="large")

    with col_form:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        with c1:
            sh  = st.slider(t['study_hours'],   0.0, 15.0, 5.0, 0.5)
            att = st.slider(t['attendance'],      0.0, 100.0, 80.0, 1.0)
            ps  = st.slider(t['previous_score'],  0.0, 100.0, 70.0, 1.0)
            sl  = st.slider(t['sleep_hours'],     3.0, 12.0,  7.0, 0.5)
        with c2:
            ext  = st.radio(t['extracurricular'], [1,0], format_func=lambda x: t['yes'] if x==1 else t['no'])
            inet = st.radio(t['internet'],        [1,0], format_func=lambda x: t['yes'] if x==1 else t['no'])
            tut  = st.radio(t['tutoring'],        [1,0], format_func=lambda x: t['yes'] if x==1 else t['no'])
            mot_map = {t['motivation_low']: 0, t['motivation_med']: 1, t['motivation_high']: 2}
            mot_label = st.select_slider(t['motivation'], options=[t['motivation_low'], t['motivation_med'], t['motivation_high']])
            mot = mot_map[mot_label]
        st.markdown('</div>', unsafe_allow_html=True)
        predict_btn = st.button(t['btn_predict'], use_container_width=True)

    with col_result:
        # Build risk score (0-100 heuristic)
        risk = 100
        risk -= min(sh / 15, 1) * 25
        risk -= min(att / 100, 1) * 30
        risk -= min(ps / 100, 1) * 20
        risk -= (1 if sl >= 6 else 0) * 8
        risk -= ext * 5
        risk -= inet * 4
        risk -= tut * 8
        risk = max(0, min(100, int(risk)))
        risk_color = "#e06b6b" if risk > 65 else ("#e8c97a" if risk > 35 else "#3ecf8e")

        st.markdown(f"""
        <div class="risk-gauge">
          <div class="risk-score" style="color:{risk_color}">{nfmt(risk, lang)}</div>
          <div class="risk-label" {'aria-label="'+t['risk_title']+'"' if lang=='Arabic' else ''}>{t['risk_title']}</div>
        </div>
        """, unsafe_allow_html=True)

        # Feature bar breakdown
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown(f'<div style="font-size:0.78rem;color:var(--text-sec);letter-spacing:0.8px;text-transform:uppercase;font-family:\'DM Mono\',monospace;margin-bottom:0.8rem;">{t["input_profile"]}</div>', unsafe_allow_html=True)
        bars = [
            (t['study_hours'],    sh/15*100,  '#c9a84c'),
            (t['attendance'],     att,         '#3ecfcf'),
            (t['previous_score'], ps,          '#8ecf3e'),
            (t['sleep_hours'],    sl/12*100,   '#cf8e3e'),
        ]
        for label, val, color in bars:
            st.markdown(f"""
            <div class="progress-wrap">
              <div class="progress-label">
                <span>{label}</span><span>{nfmt(f"{val:.0f}%", lang)}</span>
              </div>
              <div class="progress-track">
                <div class="progress-fill" style="width:{val:.0f}%;background:{color};"></div>
              </div>
            </div>""", unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

    # ── Prediction Output ──
    if predict_btn:
        new_data = np.array([[sh, att, ps, sl, ext, mot, inet, tut]])
        new_imp  = imp.transform(new_data)
        pred     = clf.predict(new_imp)[0]
        conf     = clf.predict_proba(new_imp)[0][pred]

        # Warnings
        warnings = []
        infos    = []
        if att < 60: warnings.append(t['warn_attendance'])
        if sh < 2:   warnings.append(t['warn_study'])
        if sl < 6:   warnings.append(t['warn_sleep'])
        if ext == 1: infos.append(t['info_extracurricular'])
        if tut == 1: infos.append(t['info_tutoring'])

        st.markdown("---")
        for w in warnings:
            st.markdown(f'<div class="warn-box">{w}</div>', unsafe_allow_html=True)
        for i in infos:
            st.markdown(f'<div class="info-box">{i}</div>', unsafe_allow_html=True)

        # Result
        if pred == 1:
            st.markdown(f"""
            <div class="result-pass">
              <div class="result-icon">🎉</div>
              <div class="result-text" style="color:var(--pass-green)">{t['result_pass']}</div>
              <div class="result-conf">{t['conf_label']}: {nfmt(f"{conf*100:.1f}%", lang)}</div>
            </div>""", unsafe_allow_html=True)
            st.balloons()
        else:
            st.markdown(f"""
            <div class="result-fail">
              <div class="result-icon">😞</div>
              <div class="result-text" style="color:var(--fail-red)">{t['result_fail']}</div>
              <div class="result-conf">{t['conf_label']}: {nfmt(f"{conf*100:.1f}%", lang)}</div>
            </div>""", unsafe_allow_html=True)

        # Save to history
        time_str = datetime.now().strftime('%H:%M:%S')
        st.session_state.history.append({
            'Time': format_time_arabic(time_str) if lang == 'Arabic' else time_str,
            'Study_Hrs': sh, 'Attendance': att, 'Prev_Score': ps,
            'Sleep_Hrs': sl, 'Extra': '✅' if ext else '—',
            'Tutoring': '✅' if tut else '—',
            'Motivation': ['Low','Med','High'][mot],
            'Result': t['result_pass'] if pred == 1 else t['result_fail'],
            'Confidence': f"{conf*100:.1f}%"
        })

        # Personalized tips
        st.markdown(f'<div class="section-title">{t["tips_title"]}</div>', unsafe_allow_html=True)
        tips = []
        if sh < 4:
            tips.append(("📖", "Increase Study Time", "Aim for at least 4–6 hours of focused study per day. Use the Pomodoro technique for better retention."))
        if att < 75:
            tips.append(("🏫", "Improve Attendance", "Attend at least 80% of classes. In-person learning drastically improves understanding and exam performance."))
        if sl < 7:
            tips.append(("😴", "Prioritize Sleep", "7–9 hours of sleep significantly boosts memory consolidation and next-day focus."))
        if mot == 0:
            tips.append(("🔥", "Build Motivation", "Set small, achievable daily goals. Reward progress. Consider a study group for accountability."))
        if not tut:
            tips.append(("🧑‍🏫", "Consider Tutoring", "Tutoring is one of the most effective interventions — even 1 hour/week makes a measurable difference."))
        if not tips:
            tips.append(("⭐", "Keep It Up!", "Your profile looks strong. Maintain consistency and stay on track."))

        for icon, title, desc in tips:
            st.markdown(f"""<div class="tip-card">
              <div class="tip-icon">{icon}</div>
              <div class="tip-text"><strong>{title}</strong>{desc}</div>
            </div>""", unsafe_allow_html=True)

# ═════════════════════════════════════════════
# PAGE: ANALYTICS
# ═════════════════════════════════════════════
elif page == t['nav_analytics']:
    st.markdown(f'<div class="section-title">{t["dataset_title"]}</div>', unsafe_allow_html=True)

    # Sample data table
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown(f'<p style="color:var(--text-sec);font-size:0.85rem;">{t["data_desc"]}</p>', unsafe_allow_html=True)
    st.dataframe(df.tail(5).style.format(precision=1), use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

    # Feature importance
    st.markdown(f'<div class="section-title">{t["feature_imp"]}</div>', unsafe_allow_html=True)
    st.markdown('<div class="card">', unsafe_allow_html=True)
    feat_sorted = sorted(zip(feat_names, importances), key=lambda x: x[1], reverse=True)
    colors_cycle = ['#c9a84c','#3ecfcf','#3ecf8e','#e06b8b','#8e8ecf','#cf8e3e','#8ecf3e','#e8c97a']
    for i, (fname, imp_val) in enumerate(feat_sorted):
        color = colors_cycle[i % len(colors_cycle)]
        st.markdown(f"""
        <div class="progress-wrap">
          <div class="progress-label">
            <span>{fname.replace('_',' ')}</span>
            <span>{nfmt(f"{imp_val*100:.1f}%", lang)}</span>
          </div>
          <div class="progress-track">
            <div class="progress-fill" style="width:{imp_val*100:.1f}%;background:{color};"></div>
          </div>
        </div>""", unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

    # Distribution stats
    st.markdown(f'<div class="section-title">{t["dist_summary"]}</div>', unsafe_allow_html=True)
    st.markdown('<div class="card">', unsafe_allow_html=True)
    num_cols = ['Study_Hours','Attendance','Previous_Score','Sleep_Hours']
    desc = df[num_cols].describe().round(2)
    html_table = f'<table class="styled-table"><thead><tr><th>{t["stat_feature"]}</th><th>{t["stat_mean"]}</th><th>{t["stat_std"]}</th><th>{t["stat_min"]}</th><th>{t["stat_max"]}</th></tr></thead><tbody>'
    for col in num_cols:
        html_table += f"""<tr>
          <td>{t.get(col.lower(), col.replace('_',' '))}</td>
          <td>{nfmt(desc.loc['mean',col], lang)}</td>
          <td>{nfmt(desc.loc['std',col], lang)}</td>
          <td>{nfmt(desc.loc['min',col], lang)}</td>
          <td>{nfmt(desc.loc['max',col], lang)}</td>
        </tr>"""
    html_table += '</tbody></table>'
    st.markdown(html_table, unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

    # Pass rate by motivation
    st.markdown(f'<div class="section-title">{t["pass_by_mot"]}</div>', unsafe_allow_html=True)
    st.markdown('<div class="card">', unsafe_allow_html=True)
    for lvl, label in [(0, t['motivation_low']), (1, t['motivation_med']), (2, t['motivation_high'])]:
        subset = df[df['Motivation'] == lvl]
        rate   = subset['Pass'].mean() * 100 if len(subset) else 0
        color  = '#e06b6b' if lvl==0 else ('#e8c97a' if lvl==1 else '#3ecf8e')
        st.markdown(f"""
        <div class="progress-wrap">
          <div class="progress-label"><span>Motivation: {label}</span><span>{nfmt(f"{rate:.1f}%", lang)} pass</span></div>
          <div class="progress-track">
            <div class="progress-fill" style="width:{rate:.1f}%;background:{color};"></div>
          </div>
        </div>""", unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

# ═════════════════════════════════════════════
# PAGE: COMPARE MODELS
# ═════════════════════════════════════════════
elif page == t['nav_compare']:
    st.markdown(f'<div class="section-title">{t["metrics_title"]}</div>', unsafe_allow_html=True)

    models_to_compare = ['Random Forest', 'Gradient Boosting', 'Logistic Regression']
    results = []
    progress_bar = st.progress(0)
    for i, m in enumerate(models_to_compare):
        r = build_model(m, imputer_choice, test_size)
        results.append({'Model': m, 'Accuracy': r[3], 'Precision': r[4], 'Recall': r[5],
                        'F1': r[6], 'CV Acc': r[7], 'ROC-AUC': r[8]})
        progress_bar.progress((i+1)/len(models_to_compare))
    progress_bar.empty()

    # Table
    st.markdown('<div class="card">', unsafe_allow_html=True)
    html_table = f"""<table class="styled-table">
    <thead><tr>
      <th>Model</th>
      <th>{t['accuracy']}</th>
      <th>{t['precision']}</th>
      <th>{t['recall']}</th>
      <th>{t['f1']}</th>
      <th>{t['cv']}</th>
      <th>ROC-AUC</th>
    </tr></thead><tbody>"""
    for row in results:
        best = row['Accuracy'] == max(r['Accuracy'] for r in results)
        highlight = 'color:var(--gold-light);font-weight:600;' if best else ''
        html_table += f"""<tr style="{highlight}">
          <td>{'⭐ ' if best else ''}{row['Model']}</td>
          <td>{nfmt(f"{row['Accuracy']*100:.1f}%", lang)}</td>
          <td>{nfmt(f"{row['Precision']*100:.1f}%", lang)}</td>
          <td>{nfmt(f"{row['Recall']*100:.1f}%", lang)}</td>
          <td>{nfmt(f"{row['F1']*100:.1f}%", lang)}</td>
          <td>{nfmt(f"{row['CV Acc']*100:.1f}%", lang)}</td>
          <td>{nfmt(f"{row['ROC-AUC']:.3f}", lang)}</td>
        </tr>"""
    html_table += '</tbody></table>'
    st.markdown(html_table, unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

    # Visual metric bars per model
    for row in results:
        st.markdown(f'<div class="section-title" style="font-size:1.1rem;margin-top:1.5rem;">{row["Model"]}</div>', unsafe_allow_html=True)
        st.markdown('<div class="card">', unsafe_allow_html=True)
        for metric, color in [('Accuracy','#c9a84c'),('Precision','#3ecfcf'),('Recall','#3ecf8e'),('F1','#e06b8b')]:
            v = row[metric]*100
            st.markdown(f"""
            <div class="progress-wrap">
              <div class="progress-label"><span>{metric}</span><span>{nfmt(f"{v:.1f}%", lang)}</span></div>
              <div class="progress-track"><div class="progress-fill" style="width:{v:.1f}%;background:{color};"></div></div>
            </div>""", unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

# ═════════════════════════════════════════════
# PAGE: HISTORY
# ═════════════════════════════════════════════
elif page == t['nav_history']:
    st.markdown(f'<div class="section-title">{t["hist_title"]}</div>', unsafe_allow_html=True)

    if not st.session_state.history:
        st.markdown(f'<div class="info-box">{t["hist_empty"]}</div>', unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="info-box">📋 {nfmt(len(st.session_state.history), lang)} predictions recorded this session.</div>', unsafe_allow_html=True)
        st.markdown('<div class="card">', unsafe_allow_html=True)
        for entry in reversed(st.session_state.history):
            is_pass = t['result_pass'] in entry['Result']
            badge_cls = 'hist-pass' if is_pass else 'hist-fail'
            st.markdown(f"""
            <div class="hist-row">
              <span class="hist-badge {badge_cls}">{entry['Result']}</span>
              <span style="color:var(--text-sec);font-family:'DM Mono',monospace;font-size:0.75rem;">{entry['Time']}</span>
              <span style="color:var(--text-sec);">Study: <b style="color:var(--text-pri)">{nfmt(entry['Study_Hrs'], lang)}h</b></span>
              <span style="color:var(--text-sec);">Attend: <b style="color:var(--text-pri)">{nfmt(f"{entry['Attendance']:.0f}%", lang)}</b></span>
              <span style="color:var(--text-sec);">Score: <b style="color:var(--text-pri)">{nfmt(f"{entry['Prev_Score']:.0f}%", lang)}</b></span>
              <span style="color:var(--text-sec);">Conf: <b style="color:var(--gold-light)">{nfmt(entry['Confidence'], lang)}</b></span>
              <span style="color:var(--text-sec);">Motivation: <b style="color:var(--text-pri)">{entry['Motivation']}</b></span>
            </div>""", unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

        # Summary stats
        pass_count = sum(1 for e in st.session_state.history if t['result_pass'] in e['Result'])
        fail_count = len(st.session_state.history) - pass_count
        st.markdown(f"""
        <div class="metric-row" style="margin-top:1.2rem;">
          <div class="metric-card green">
            <div class="metric-label">{t['passes_pred']}</div>
            <div class="metric-value green">{nfmt(pass_count, lang)}</div>
          </div>
          <div class="metric-card rose">
            <div class="metric-label">{t['fails_pred']}</div>
            <div class="metric-value rose">{nfmt(fail_count, lang)}</div>
          </div>
          <div class="metric-card gold">
            <div class="metric-label">{t['session_total']}</div>
            <div class="metric-value gold">{nfmt(len(st.session_state.history), lang)}</div>
          </div>
        </div>""", unsafe_allow_html=True)

if lang == 'Arabic':
    st.markdown('</div>', unsafe_allow_html=True)