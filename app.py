from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    silhouette_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


st.set_page_config(
    page_title="Football Match Analytics",
    page_icon="⚽",
    layout="wide",
)

SEASONS = {
    "1819": "2018–19",
    "1920": "2019–20",
    "2021": "2020–21",
    "2122": "2021–22",
    "2223": "2022–23",
    "2324": "2023–24",
    "2425": "2024–25",
}
BASE_URL = "https://www.football-data.co.uk/mmz4281"
FEATURES = ["HTHG", "HTAG", "HTR_A", "HTR_D", "HTR_H"]
RESULT_NAMES = {"H": "Home win", "D": "Draw", "A": "Away win"}


@st.cache_data(ttl=3600, show_spinner="Loading match data...")
def load_matches() -> pd.DataFrame:
    required = ["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR", "HTHG", "HTAG", "HTR"]
    tables = []

    for code, label in SEASONS.items():
        url = f"{BASE_URL}/{code}/E0.csv"
        table = pd.read_csv(url, encoding="latin-1")
        table.columns = table.columns.str.strip()
        missing = [column for column in required if column not in table.columns]
        if missing:
            raise ValueError(f"The {label} CSV is missing columns: {', '.join(missing)}")
        table = table[required].copy()
        table["Season"] = label
        tables.append(table)

    matches = pd.concat(tables, ignore_index=True)
    matches["Date"] = pd.to_datetime(matches["Date"], dayfirst=True, errors="coerce")
    for column in ["FTHG", "FTAG", "HTHG", "HTAG"]:
        matches[column] = pd.to_numeric(matches[column], errors="coerce")

    matches = matches.dropna(subset=required).copy()
    score_columns = ["FTHG", "FTAG", "HTHG", "HTAG"]
    matches = matches.loc[~(matches[score_columns] < 0).any(axis=1)].copy()
    matches[score_columns] = matches[score_columns].astype(int)
    matches = matches.sort_values(["Date", "Season"]).reset_index(drop=True)
    matches["total_goals"] = matches["FTHG"] + matches["FTAG"]
    matches["second_half_goals"] = matches["total_goals"] - matches["HTHG"] - matches["HTAG"]
    matches["home_win"] = (matches["FTR"] == "H").astype(int)
    return matches


def make_features(data: pd.DataFrame) -> pd.DataFrame:
    features = data[["HTHG", "HTAG"]].astype(float).copy()
    for result in ["A", "D", "H"]:
        features[f"HTR_{result}"] = (data["HTR"] == result).astype(int)
    return features[FEATURES]


@st.cache_resource(show_spinner="Training the example models...")
def get_models():
    data = load_matches().sort_values("Date").reset_index(drop=True)
    x = make_features(data)
    y_result = data["FTR"]
    y_second_half_goals = data["second_half_goals"]

    split_at = int(len(data) * 0.8)
    x_train, x_test = x.iloc[:split_at], x.iloc[split_at:]
    y_train, y_test = y_result.iloc[:split_at], y_result.iloc[split_at:]

    result_eval = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42),
    )
    result_eval.fit(x_train, y_train)
    heldout_prediction = result_eval.predict(x_test)
    holdout_metrics = {
        "accuracy": accuracy_score(y_test, heldout_prediction),
        "balanced_accuracy": balanced_accuracy_score(y_test, heldout_prediction),
        "confusion": confusion_matrix(y_test, heldout_prediction, labels=["H", "D", "A"]),
        "test_matches": len(y_test),
    }

    result_model = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42),
    )
    result_model.fit(x, y_result)

    goal_eval = make_pipeline(StandardScaler(), LinearRegression())
    goal_eval.fit(x_train, y_second_half_goals.iloc[:split_at])
    second_half_prediction = np.maximum(0, goal_eval.predict(x_test))
    holdout_metrics["goal_mae"] = mean_absolute_error(
        y_second_half_goals.iloc[split_at:], second_half_prediction
    )
    holdout_metrics["goal_rmse"] = np.sqrt(mean_squared_error(
        y_second_half_goals.iloc[split_at:], second_half_prediction
    ))

    goal_model = make_pipeline(StandardScaler(), LinearRegression())
    goal_model.fit(x, y_second_half_goals)
    return result_model, goal_model, holdout_metrics


def build_team_seasons(data: pd.DataFrame) -> pd.DataFrame:
    home_rows = pd.DataFrame({
        "Season": data["Season"],
        "Team": data["HomeTeam"],
        "GF": data["FTHG"],
        "GA": data["FTAG"],
        "points": np.select(
            [data["FTHG"] > data["FTAG"], data["FTHG"] == data["FTAG"]], [3, 1], default=0
        ),
        "win": (data["FTHG"] > data["FTAG"]).astype(int),
        "draw": (data["FTHG"] == data["FTAG"]).astype(int),
    })
    away_rows = pd.DataFrame({
        "Season": data["Season"],
        "Team": data["AwayTeam"],
        "GF": data["FTAG"],
        "GA": data["FTHG"],
        "points": np.select(
            [data["FTAG"] > data["FTHG"], data["FTAG"] == data["FTHG"]], [3, 1], default=0
        ),
        "win": (data["FTAG"] > data["FTHG"]).astype(int),
        "draw": (data["FTAG"] == data["FTHG"]).astype(int),
    })
    team_matches = pd.concat([home_rows, away_rows], ignore_index=True)
    summary = team_matches.groupby(["Season", "Team"]).agg(
        matches_played=("Team", "size"),
        goals_for=("GF", "sum"),
        goals_against=("GA", "sum"),
        points=("points", "sum"),
        wins=("win", "sum"),
        draws=("draw", "sum"),
    ).reset_index()

    summary["goals_for_per_match"] = summary["goals_for"] / summary["matches_played"]
    summary["goals_against_per_match"] = summary["goals_against"] / summary["matches_played"]
    summary["goal_difference_per_match"] = (
        summary["goals_for"] - summary["goals_against"]
    ) / summary["matches_played"]
    summary["points_per_match"] = summary["points"] / summary["matches_played"]
    summary["win_rate"] = summary["wins"] / summary["matches_played"]
    summary["draw_rate"] = summary["draws"] / summary["matches_played"]
    return summary


st.markdown(
    """
    <style>
      .block-container {padding-top: 2rem; padding-bottom: 3rem;}
      h1 {letter-spacing: -0.035em;}
      [data-testid="stMetric"] {
        background: #f5f7fa;
        padding: 14px 16px;
        border-radius: 12px;
      }
      [data-testid="stMetricLabel"],
      [data-testid="stMetricLabel"] p,
      [data-testid="stMetricValue"],
      [data-testid="stMetricValue"] div {
        color: #172033 !important;
        opacity: 1 !important;
      }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("⚽ Football Match Analytics")
st.caption("Explore Premier League results, estimate outcomes at half-time, and compare team-season styles.")

try:
    all_matches = load_matches()
except Exception as error:
    st.error("I couldn't load the match CSV files. Check your internet connection and try again.")
    st.exception(error)
    st.stop()

with st.sidebar:
    st.header("Explore")
    page = st.radio(
        "Choose a page",
        ["Overview", "Match explorer", "Half-time predictor", "Team clusters", "About"],
        label_visibility="collapsed",
    )
    season_options = sorted(all_matches["Season"].unique(), reverse=True)
    selected_seasons = st.multiselect("Seasons", season_options, default=season_options)

if not selected_seasons:
    st.info("Choose at least one season in the sidebar.")
    st.stop()

view = all_matches[all_matches["Season"].isin(selected_seasons)].copy()

if page == "Overview":
    st.subheader("Premier League at a glance")
    st.write("Use the season selector to focus the charts. The prediction model uses half-time information only.")

    total_matches = len(view)
    average_goals = view["total_goals"].mean()
    home_rate = (view["FTR"] == "H").mean()
    draw_rate = (view["FTR"] == "D").mean()
    away_rate = (view["FTR"] == "A").mean()

    metric_cols = st.columns(4)
    metric_cols[0].metric("Matches", f"{total_matches:,}")
    metric_cols[1].metric("Goals per match", f"{average_goals:.2f}")
    metric_cols[2].metric("Home wins", f"{home_rate:.1%}")
    metric_cols[3].metric("Draws", f"{draw_rate:.1%}")

    outcomes = pd.DataFrame({
        "Result": ["Home win", "Draw", "Away win"],
        "Share": [home_rate, draw_rate, away_rate],
    })
    season_goals = view.groupby("Season", as_index=False).agg(
        matches=("FTR", "size"),
        average_goals=("total_goals", "mean"),
        home_wins=("home_win", "sum"),
    )

    left, right = st.columns(2)
    with left:
        st.markdown("#### Result mix")
        st.plotly_chart(
            px.pie(outcomes, names="Result", values="Share", hole=0.55,
                   color="Result", color_discrete_map={"Home win": "#147d64", "Draw": "#e0a328", "Away win": "#d95d55"}),
            use_container_width=True,
        )
    with right:
        st.markdown("#### Average goals by season")
        st.plotly_chart(
            px.line(season_goals, x="Season", y="average_goals", markers=True,
                    labels={"average_goals": "Goals per match"}),
            use_container_width=True,
        )

    st.markdown("#### Season summary")
    st.dataframe(season_goals, use_container_width=True, hide_index=True)

elif page == "Match explorer":
    st.subheader("Match explorer")
    c1, c2, c3 = st.columns([1.4, 1, 1])
    with c1:
        teams = sorted(set(view["HomeTeam"]).union(view["AwayTeam"]))
        team_choice = st.selectbox("Team", ["All teams"] + teams)
    with c2:
        result_choice = st.multiselect(
            "Full-time result", ["H", "D", "A"], default=["H", "D", "A"],
            format_func=lambda value: RESULT_NAMES[value],
        )
    with c3:
        minimum_goals = st.slider("Minimum match goals", 0, int(view["total_goals"].max()), 0)

    filtered = view[view["FTR"].isin(result_choice) & (view["total_goals"] >= minimum_goals)]
    if team_choice != "All teams":
        filtered = filtered[(filtered["HomeTeam"] == team_choice) | (filtered["AwayTeam"] == team_choice)]

    st.metric("Matches found", f"{len(filtered):,}")
    display_table = filtered[["Date", "Season", "HomeTeam", "HTHG", "HTAG", "AwayTeam", "FTHG", "FTAG", "FTR"]].copy()
    display_table["FTR"] = display_table["FTR"].map(RESULT_NAMES)
    st.dataframe(display_table.sort_values("Date", ascending=False), use_container_width=True, hide_index=True)

elif page == "Half-time predictor":
    st.subheader("Predict from the half-time score")
    st.write("Enter the half-time score. The model estimates the full-time result and the number of second-half goals from historical matches.")

    result_model, goal_model, model_metrics = get_models()
    input_left, input_right = st.columns([1, 1.4])
    with input_left:
        home_ht = st.number_input("Home goals at half-time", min_value=0, max_value=10, value=0, step=1)
        away_ht = st.number_input("Away goals at half-time", min_value=0, max_value=10, value=0, step=1)
        predict_button = st.button("Estimate full-time outcome", type="primary", use_container_width=True)

    current_ht_result = "H" if home_ht > away_ht else "A" if home_ht < away_ht else "D"
    input_features = pd.DataFrame([{
        "HTHG": float(home_ht),
        "HTAG": float(away_ht),
        "HTR_A": int(current_ht_result == "A"),
        "HTR_D": int(current_ht_result == "D"),
        "HTR_H": int(current_ht_result == "H"),
    }], columns=FEATURES)

    with input_right:
        st.markdown("#### Held-out model performance")
        perf = st.columns(3)
        perf[0].metric("Result accuracy", f"{model_metrics['accuracy']:.1%}")
        perf[1].metric("Balanced accuracy", f"{model_metrics['balanced_accuracy']:.1%}")
        perf[2].metric("Second-half goals MAE", f"{model_metrics['goal_mae']:.2f}")
        st.caption(f"Metrics come from the newest {model_metrics['test_matches']:,} matches held out from training.")

    if predict_button:
        predicted_result = result_model.predict(input_features)[0]
        probabilities = result_model.predict_proba(input_features)[0]
        result_classes = result_model.named_steps["logisticregression"].classes_
        probability_table = pd.DataFrame({
            "Outcome": [RESULT_NAMES[label] for label in result_classes],
            "Probability": probabilities,
        }).sort_values("Probability", ascending=False)

        estimated_second_half_goals = max(0.0, float(goal_model.predict(input_features)[0]))
        expected_total = home_ht + away_ht + estimated_second_half_goals

        st.markdown("---")
        result_col, goals_col = st.columns(2)
        result_col.metric("Most likely full-time result", RESULT_NAMES[predicted_result])
        goals_col.metric("Estimated final total goals", f"{expected_total:.1f}")
        st.markdown("#### Outcome probabilities")
        st.bar_chart(probability_table.set_index("Outcome"))
        st.caption(f"Estimated second-half goals: {estimated_second_half_goals:.1f}")
    else:
        st.info("Enter a half-time score and select **Estimate full-time outcome**.")

    st.markdown("#### Confusion matrix on held-out matches")
    matrix = pd.DataFrame(
        model_metrics["confusion"],
        index=["Actual home win", "Actual draw", "Actual away win"],
        columns=["Predicted home win", "Predicted draw", "Predicted away win"],
    )
    st.dataframe(matrix, use_container_width=True)

elif page == "Team clusters":
    st.subheader("Team-season clusters")
    st.write("Clusters group team-seasons with similar goals, points, and win rates. They are descriptive groups, not rankings.")
    team_seasons = build_team_seasons(view)

    cluster_features = [
        "goals_for_per_match", "goals_against_per_match", "goal_difference_per_match", "points_per_match", "win_rate"
    ]
    max_clusters = min(8, len(team_seasons) - 1)
    if max_clusters < 2:
        st.warning("Choose more seasons to make clusters.")
        st.stop()
    cluster_count = st.slider("Number of clusters", min_value=2, max_value=max_clusters, value=min(4, max_clusters))

    scaled = StandardScaler().fit_transform(team_seasons[cluster_features])
    cluster_model = KMeans(n_clusters=cluster_count, n_init=20, random_state=42)
    team_seasons["Cluster"] = cluster_model.fit_predict(scaled)
    st.metric("Silhouette score", f"{silhouette_score(scaled, team_seasons['Cluster']):.3f}")

    scatter = px.scatter(
        team_seasons,
        x="goals_for_per_match",
        y="goals_against_per_match",
        color=team_seasons["Cluster"].astype(str),
        hover_name="Team",
        hover_data={"Season": True, "points_per_match": ":.2f", "win_rate": ":.1%", "Cluster": False},
        labels={
            "goals_for_per_match": "Goals scored per match",
            "goals_against_per_match": "Goals conceded per match",
            "color": "Cluster",
        },
        title="Team-season profiles",
    )
    st.plotly_chart(scatter, use_container_width=True)

    st.markdown("#### Average profile in each cluster")
    profile = team_seasons.groupby("Cluster")[cluster_features].mean().round(2)
    st.dataframe(profile, use_container_width=True)

    st.markdown("#### Team-season rows")
    st.dataframe(
        team_seasons.sort_values(["Season", "points_per_match"], ascending=[False, False]),
        use_container_width=True,
        hide_index=True,
    )

else:
    st.subheader("About this project")
    st.markdown(
        """
        **Project question:** Can half-time information help estimate a full-time match outcome?

        **Data:** Completed English Premier League seasons from 2018–19 through 2024–25. Match CSVs are loaded from [football-data.co.uk](https://www.football-data.co.uk/englandm.php).

        **Methods:** Logistic regression predicts home win, draw, or away win. Linear regression estimates second-half goals. K-means groups team-seasons using performance summaries.

        **Data timing:** The prediction inputs are half-time goals and half-time result. Full-time scores are targets and are not used as model inputs.

        **Limit:** This is an educational historical model. It summarizes prior matches and should not be treated as a guarantee about future results.
        """
    )

    st.markdown("#### Fields shown")
    st.dataframe(pd.DataFrame({
        "Field": ["HTHG / HTAG", "HTR", "FTHG / FTAG", "FTR"],
        "Meaning": [
            "Half-time home and away goals",
            "Half-time result: home lead, draw, or away lead",
            "Full-time home and away goals",
            "Full-time result: home win, draw, or away win",
        ],
    }), use_container_width=True, hide_index=True)

st.divider()
st.caption("Football Match Analytics · Data source: football-data.co.uk · Built for learning data science")
