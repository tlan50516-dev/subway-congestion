"""
지하철 칸별 혼잡도 예측 & 여유 칸 추천 서비스
Step 04. Streamlit 데모 앱

실행 방법:
  streamlit run 04_demo.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import pickle, json, os
from datetime import datetime

# ─────────────────────────────────────────
# 페이지 설정
# ─────────────────────────────────────────
st.set_page_config(
    page_title="지하철 칸별 혼잡도 예측",
    page_icon="🚇",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────
# CSS
# ─────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        font-size: 2rem; font-weight: 700;
        background: linear-gradient(90deg, #1a73e8, #0f5bb5);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    .sub-header { color: #666; font-size: 0.95rem; margin-bottom: 1.5rem; }
    .metric-card {
        background: #f8f9ff; border: 1px solid #e0e7ff;
        border-radius: 12px; padding: 1rem 1.2rem; text-align: center;
    }
    .metric-title { font-size: 0.8rem; color: #666; margin-bottom: 0.3rem; }
    .metric-value { font-size: 1.8rem; font-weight: 700; }
    .car-container {
        display: flex; gap: 6px; flex-wrap: nowrap;
        overflow-x: auto; padding: 1rem 0;
    }
    .car-box {
        min-width: 64px; height: 90px; border-radius: 10px;
        display: flex; flex-direction: column;
        align-items: center; justify-content: center;
        font-weight: 600; font-size: 0.85rem;
        border: 2px solid transparent; cursor: default;
        transition: transform 0.2s;
        flex-shrink: 0;
    }
    .car-box:hover { transform: translateY(-3px); }
    .car-num { font-size: 0.7rem; opacity: 0.7; margin-bottom: 2px; }
    .car-score { font-size: 1.1rem; font-weight: 700; }
    .car-label { font-size: 0.65rem; margin-top: 2px; }
    .recommend-badge {
        background: #e8f5e9; color: #2e7d32;
        border: 2px solid #4caf50; border-radius: 10px;
    }
    .section-title { font-size: 1.1rem; font-weight: 600; margin: 1rem 0 0.5rem; }
    .insight-box {
        background: #f0f7ff; border-left: 4px solid #1a73e8;
        border-radius: 0 8px 8px 0; padding: 0.8rem 1rem;
        margin: 0.5rem 0; font-size: 0.9rem;
    }
    .stButton > button {
        width: 100%; background: #1a73e8; color: white;
        font-weight: 600; border: none; border-radius: 10px;
        padding: 0.7rem; font-size: 1rem;
    }
    .stButton > button:hover { background: #1557b0; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────
# 데이터 & 모델 로드
# ─────────────────────────────────────────
MODEL_DIR = "models"
PROC_DIR  = "data/processed"

@st.cache_resource
def load_models():
    xgb        = pickle.load(open(f"{MODEL_DIR}/xgb_model.pkl",  "rb"))
    car_models = pickle.load(open(f"{MODEL_DIR}/car_models.pkl", "rb"))
    meta       = json.load(open(f"{PROC_DIR}/feature_meta.json", encoding="utf-8"))
    return xgb, car_models, meta

@st.cache_data
def load_station_data():
    # 앱용 경량 데이터 사용 (역/시간대별 평균 집계본)
    df = pd.read_csv(f"{PROC_DIR}/subway_app_data.csv", encoding="utf-8-sig")
    return df

xgb_model, car_models, meta = load_models()
df_all = load_station_data()

FEATURES  = meta["feature_cols"]
LABEL_MAP = {0: "여유", 1: "보통", 2: "혼잡", 3: "매우혼잡"}
LABEL_COLOR = {
    0: ("#e8f5e9", "#2e7d32", "🟢"),
    1: ("#fff8e1", "#f57f17", "🟡"),
    2: ("#fff3e0", "#e65100", "🟠"),
    3: ("#ffebee", "#c62828", "🔴"),
}

# 역 유형 매핑
STATION_TYPE_MAP = {
    "환승": 5, "오피스": 4, "상업": 3, "대학": 3,
    "터미널": 3, "주거": 2, "산업": 2, "일반": 1,
}

# ─────────────────────────────────────────
# 헬퍼 함수
# ─────────────────────────────────────────
def get_rush_type(hour, is_weekend):
    if is_weekend: return "주말"
    if hour in [7, 8, 9]: return "출근러시"
    if hour in [18, 19, 20]: return "퇴근러시"
    if hour in [12, 13]: return "점심"
    if hour <= 6: return "이른아침"
    if hour >= 22: return "심야"
    return "평시"

def build_features(line, station, hour, weekday, month, sta_type_cd):
    is_weekend = 1 if weekday >= 5 else 0
    rush_type  = get_rush_type(hour, is_weekend)
    is_rush    = 1 if rush_type in ["출근러시", "퇴근러시"] else 0

    # 역별 평균 승하차 (학습 데이터 기반)
    sub = df_all[(df_all["LINE_NUM"] == line) & (df_all["SUB_STA_NM"] == station)]
    if len(sub) == 0:
        sta_mean = 10000
        ride_ratio = 0.5
        ride_num = 10000
        alight_num = 8500
    else:
        sta_mean   = int(sub["STA_MEAN_RIDE"].mean())
        # 현재 시간대 평균으로 ride_ratio 계산
        sub_hour = sub[sub["HOUR_CD"] == hour]
        if len(sub_hour) > 0:
            ride_num   = int(sub_hour["RIDE_PASGR_NUM"].mean())
            alight_num = int(sub_hour["ALIGHT_PASGR_NUM"].mean())
            sta_max    = int(sub["RIDE_PASGR_NUM"].max())
            ride_ratio = round(ride_num / sta_max if sta_max > 0 else 0.5, 3)
        else:
            ride_num   = sta_mean
            alight_num = int(sta_mean * 0.85)
            ride_ratio = 0.5

    row = {
        "HOUR_CD":          hour,
        "HOUR_SIN":         round(np.sin(2 * np.pi * hour / 24), 4),
        "HOUR_COS":         round(np.cos(2 * np.pi * hour / 24), 4),
        "WEEKDAY":          weekday,
        "DOW_SIN":          round(np.sin(2 * np.pi * weekday / 7), 4),
        "DOW_COS":          round(np.cos(2 * np.pi * weekday / 7), 4),
        "IS_WEEKEND":       is_weekend,
        "IS_RUSH":          is_rush,
        "MONTH":            month,
        "QUARTER":          (month - 1) // 3 + 1,
        "LINE_CD":          1 if line == "1호선" else 2,
        "STATION_TYPE_CD":  sta_type_cd,
        "STA_MEAN_RIDE":    sta_mean,
        "RIDE_RATIO":       ride_ratio,
        "RIDE_PASGR_NUM":   ride_num,
        "ALIGHT_PASGR_NUM": alight_num,
    }
    return pd.DataFrame([row])[FEATURES], rush_type, ride_num

def predict_congestion(X):
    cong_cd    = int(xgb_model.predict(X)[0])
    cong_proba = xgb_model.predict_proba(X)[0]
    car_scores = {}
    for i in range(1, 11):
        col = f"CAR_{i:02d}_SCORE"
        sc  = float(car_models[col].predict(X)[0])
        car_scores[i] = round(np.clip(sc, 0, 100), 1)
    return cong_cd, cong_proba, car_scores

def score_to_color(score):
    if score < 30:   return ("#e8f5e9", "#2e7d32")
    if score < 55:   return ("#fff8e1", "#f57f17")
    if score < 75:   return ("#fff3e0", "#e65100")
    return ("#ffebee", "#c62828")

def render_car_html(car_scores, top3_cars):
    html = '<div class="car-container">'
    for car, score in car_scores.items():
        bg, fg = score_to_color(score)
        is_rec = car in top3_cars
        border = "border: 2px solid #4caf50;" if is_rec else "border: 1.5px solid #ddd;"
        label  = "추천" if is_rec else ("여유" if score < 30 else "보통" if score < 55 else "혼잡" if score < 75 else "만원")
        star   = "⭐" if is_rec else ""
        html += f"""
        <div class="car-box" style="background:{bg};color:{fg};{border}">
          <div class="car-num">{car}번 칸</div>
          <div class="car-score">{score:.0f}</div>
          <div class="car-label">{star}{label}</div>
        </div>"""
    html += "</div>"
    return html

# ─────────────────────────────────────────
# 사이드바
# ─────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🚇 탑승 조건 설정")
    st.markdown("---")

    line = st.selectbox("노선 선택", ["1호선", "수인분당선"])

    stations_in_line = sorted(df_all[df_all["LINE_NUM"] == line]["SUB_STA_NM"].unique())
    station = st.selectbox("출발역 선택", stations_in_line)

    # 역 유형 자동 조회
    sta_type_row = df_all[(df_all["LINE_NUM"] == line) & (df_all["SUB_STA_NM"] == station)]
    if len(sta_type_row) > 0:
        sta_type     = sta_type_row["STATION_TYPE"].iloc[0]
        sta_type_cd  = STATION_TYPE_MAP.get(sta_type, 1)
    else:
        sta_type, sta_type_cd = "일반", 1

    st.caption(f"역 유형: {sta_type}")
    st.markdown("---")

    now   = datetime.now()
    month = st.slider("월", 1, 12, now.month)

    weekday_labels = ["월요일", "화요일", "수요일", "목요일", "금요일", "토요일", "일요일"]
    weekday = st.selectbox("요일", range(7), format_func=lambda x: weekday_labels[x],
                           index=now.weekday())

    hour = st.slider("시간대", 5, 23, now.hour if 5 <= now.hour <= 23 else 8,
                     format="%d시")

    st.markdown("---")
    predict_btn = st.button("🔍 혼잡도 예측 & 칸 추천")

# ─────────────────────────────────────────
# 메인 화면
# ─────────────────────────────────────────
st.markdown('<p class="main-header">🚇 지하철 칸별 혼잡도 예측</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">1호선 · 수인분당선  |  AI 기반 실시간 여유 칸 추천 서비스</p>',
            unsafe_allow_html=True)

# ── 초기 화면: 데이터 요약 ──────────────────────────────────
if not predict_btn:
    st.markdown("### 📊 학습 데이터 현황")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown('<div class="metric-card"><div class="metric-title">총 학습 데이터</div>'
                    '<div class="metric-value" style="color:#1a73e8">90,404</div>'
                    '<div class="metric-title">건</div></div>', unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="metric-card"><div class="metric-title">XGBoost 정확도</div>'
                    '<div class="metric-value" style="color:#1a73e8">97.7%</div>'
                    '<div class="metric-title">4-class F1</div></div>', unsafe_allow_html=True)
    with c3:
        st.markdown('<div class="metric-card"><div class="metric-title">분석 역 수</div>'
                    '<div class="metric-value" style="color:#0f5bb5">54</div>'
                    '<div class="metric-title">개 역</div></div>', unsafe_allow_html=True)
    with c4:
        st.markdown('<div class="metric-card"><div class="metric-title">칸별 예측 R²</div>'
                    '<div class="metric-value" style="color:#0f5bb5">0.977</div>'
                    '<div class="metric-title">회귀 모델</div></div>', unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("#### 사용 방법")
    st.info("👈 왼쪽 사이드바에서 **노선 → 역 → 시간대**를 선택하고\n\n"
            "**🔍 혼잡도 예측 & 칸 추천** 버튼을 누르세요.")

    st.markdown("#### 혼잡도 기준")
    cols = st.columns(4)
    levels = [("🟢 여유", "점수 0~30", "#e8f5e9", "#2e7d32"),
              ("🟡 보통", "점수 30~55", "#fff8e1", "#f57f17"),
              ("🟠 혼잡", "점수 55~75", "#fff3e0", "#e65100"),
              ("🔴 매우혼잡", "점수 75~100", "#ffebee", "#c62828")]
    for col, (label, score, bg, fg) in zip(cols, levels):
        with col:
            st.markdown(
                f'<div style="background:{bg};color:{fg};border-radius:10px;'
                f'padding:0.8rem;text-align:center;font-weight:600;">'
                f'{label}<br><span style="font-size:0.8rem;font-weight:400">{score}</span></div>',
                unsafe_allow_html=True)

# ── 예측 결과 ────────────────────────────────────────────
else:
    X, rush_type, ride_num = build_features(
        line, station, hour, weekday, month, sta_type_cd
    )
    cong_cd, cong_proba, car_scores = predict_congestion(X)

    bg, fg, icon = LABEL_COLOR[cong_cd]
    label        = LABEL_MAP[cong_cd]

    sorted_cars  = sorted(car_scores.items(), key=lambda x: x[1])
    top3_cars    = [c[0] for c in sorted_cars[:3]]

    # ── 상단: 핵심 결과 ──
    st.markdown(f"### {icon} {line} {station}역  ·  {weekday_labels[weekday]} {hour}시")

    c1, c2, c3, c4 = st.columns([2, 1, 1, 1])
    with c1:
        st.markdown(
            f'<div style="background:{bg};border:2px solid {fg};border-radius:14px;'
            f'padding:1.2rem 1.5rem;text-align:center;">'
            f'<div style="font-size:0.85rem;color:{fg};margin-bottom:4px">전체 혼잡도</div>'
            f'<div style="font-size:2.2rem;font-weight:700;color:{fg}">{icon} {label}</div>'
            f'<div style="font-size:0.8rem;color:{fg};margin-top:4px">{rush_type}</div>'
            f'</div>', unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="metric-card"><div class="metric-title">추천 1순위</div>'
                    f'<div class="metric-value" style="color:#2e7d32">{top3_cars[0]}번</div>'
                    f'<div class="metric-title">점수 {car_scores[top3_cars[0]]:.0f}</div></div>',
                    unsafe_allow_html=True)
    with c3:
        st.markdown('<div class="metric-card"><div class="metric-title">추천 2순위</div>'
                    f'<div class="metric-value" style="color:#388e3c">{top3_cars[1]}번</div>'
                    f'<div class="metric-title">점수 {car_scores[top3_cars[1]]:.0f}</div></div>',
                    unsafe_allow_html=True)
    with c4:
        st.markdown('<div class="metric-card"><div class="metric-title">추천 3순위</div>'
                    f'<div class="metric-value" style="color:#43a047">{top3_cars[2]}번</div>'
                    f'<div class="metric-title">점수 {car_scores[top3_cars[2]]:.0f}</div></div>',
                    unsafe_allow_html=True)

    st.markdown("---")

    # ── 칸별 시각화 ──
    st.markdown('<p class="section-title">🚃 칸별 혼잡도 (점수 낮을수록 여유)</p>',
                unsafe_allow_html=True)
    st.markdown(
        '<div style="font-size:0.8rem;color:#888;margin-bottom:4px">'
        '⭐ 추천 칸  |  점수: 0~30 여유 / 30~55 보통 / 55~75 혼잡 / 75+ 매우혼잡</div>',
        unsafe_allow_html=True)
    st.markdown(render_car_html(car_scores, top3_cars), unsafe_allow_html=True)

    # ── 확률 분포 ──
    st.markdown("---")
    col_l, col_r = st.columns(2)

    with col_l:
        st.markdown('<p class="section-title">📈 클래스별 예측 확률</p>',
                    unsafe_allow_html=True)
        for i, (lbl, prob) in enumerate(zip(LABEL_MAP.values(), cong_proba)):
            bg_p, fg_p, _ = LABEL_COLOR[i]
            st.markdown(
                f'<div style="display:flex;align-items:center;gap:10px;margin-bottom:8px">'
                f'<span style="width:60px;font-size:0.85rem;color:#555">{lbl}</span>'
                f'<div style="flex:1;background:#f0f0f0;border-radius:6px;height:22px;overflow:hidden">'
                f'<div style="width:{prob*100:.1f}%;background:{fg_p};height:100%;border-radius:6px;'
                f'display:flex;align-items:center;padding-left:8px;color:white;font-size:0.8rem;font-weight:600">'
                f'{prob*100:.1f}%</div></div></div>',
                unsafe_allow_html=True)

    with col_r:
        st.markdown('<p class="section-title">💡 탑승 인사이트</p>', unsafe_allow_html=True)

        # 동적 인사이트 생성
        min_score = car_scores[top3_cars[0]]
        max_score = max(car_scores.values())
        diff      = max_score - min_score

        insights = []

        if rush_type == "출근러시":
            insights.append(f"출근 시간대({hour}시)는 앞 칸에 승객이 집중됩니다. "
                            f"{top3_cars[0]}번 칸을 이용하세요.")
        elif rush_type == "퇴근러시":
            insights.append(f"퇴근 시간대({hour}시)는 뒤 칸이 혼잡합니다. "
                            f"앞쪽 {top3_cars[0]}번 칸이 상대적으로 여유롭습니다.")
        elif rush_type == "주말":
            insights.append("주말은 중간 칸이 가장 여유로운 경향이 있습니다.")
        else:
            insights.append(f"현재 {rush_type} 시간대로 전반적으로 여유 있습니다.")

        if diff > 20:
            insights.append(f"칸별 혼잡도 차이가 {diff:.0f}점으로 크게 납니다. "
                            f"칸 선택이 매우 중요한 상황입니다.")
        else:
            insights.append(f"칸별 혼잡도 차이가 {diff:.0f}점으로 비교적 균등합니다.")

        if sta_type in ["환승", "터미널"]:
            insights.append(f"{station}역은 {sta_type}역으로 환승객이 많아 "
                            f"계단 근처 칸이 특히 혼잡합니다.")

        for ins in insights:
            st.markdown(f'<div class="insight-box">💡 {ins}</div>',
                        unsafe_allow_html=True)

    # ── 시간대별 혼잡도 추이 ──
    st.markdown("---")
    st.markdown('<p class="section-title">📅 오늘 하루 혼잡도 추이 (예측)</p>',
                unsafe_allow_html=True)

    hours_all   = list(range(5, 24))
    trend_scores = []
    for h in hours_all:
        X_h, _, _ = build_features(line, station, h, weekday, month, sta_type_cd)
        _, _, cs   = predict_congestion(X_h)
        trend_scores.append(round(np.mean(list(cs.values())), 1))

    trend_df = pd.DataFrame({"시간": [f"{h}시" for h in hours_all],
                              "평균혼잡도": trend_scores})

    chart_data = pd.DataFrame(trend_scores, index=[f"{h}시" for h in hours_all],
                               columns=["평균혼잡도"])
    st.area_chart(chart_data, color="#1a73e8", height=200)

    selected_idx = hours_all.index(hour)
    peak_idx     = trend_scores.index(max(trend_scores))
    st.caption(f"현재 선택 시간 {hour}시 예측 점수: {trend_scores[selected_idx]:.1f}  |  "
               f"오늘 최대 혼잡: {hours_all[peak_idx]}시 ({trend_scores[peak_idx]:.1f}점)")

# ─────────────────────────────────────────
# 푸터
# ─────────────────────────────────────────
st.markdown("---")
st.caption("데이터: 서울 열린데이터광장 (OA-12252) 기반 시뮬레이션  |  "
           "모델: XGBoost (정확도 97.7%)  |  1호선 · 수인분당선")
