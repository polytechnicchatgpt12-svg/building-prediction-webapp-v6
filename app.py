
import os
import io
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

from building_project_predictor import BuildingPredictor

APP_TITLE = "Building Project Prediction System"
APP_VERSION = "v4.0 - Real Python Prediction Logic"
DATA_FILE = "D_Building_2000_prediction_dataset.xlsx"
APP_LOGO = "app_logo.png"
UNIVERSITY_LOGO = "university_logo.png"

STUDENTS = "Hashemi Sayed Baset; Salehy Sayed Moh Meraj"
SUPERVISOR = "Mikheev Pavel Yurievich"
UNIVERSITY = "Peter the Great St. Petersburg Polytechnic University (SPbSTU)"

st.set_page_config(page_title=APP_TITLE, page_icon="🏗️", layout="wide", initial_sidebar_state="collapsed")

CUSTOM_CSS = """
<style>
:root {
    --navy: #0B1F3A;
    --blue: #163A70;
    --accent: #2E86DE;
    --light: #F4F7FB;
    --soft: #EEF5FF;
    --ink: #111827;
    --muted: #64748B;
}
.block-container {padding-top: 1.25rem; padding-bottom: 2.2rem; max-width: 1420px;}
.hero {
    position: relative;
    overflow: hidden;
    padding: 1.6rem 1.8rem;
    border-radius: 28px;
    background: radial-gradient(circle at top right, rgba(46,134,222,.55), transparent 33%), linear-gradient(135deg, #07172D 0%, #143563 50%, #2E86DE 100%);
    color: white;
    box-shadow: 0 18px 48px rgba(13,42,86,.18);
    margin-bottom: 1.2rem;
}
.hero h1 {font-size: 2.2rem; margin: .15rem 0 .35rem 0; letter-spacing: -.03em;}
.hero p {font-size: 1.02rem; opacity: .94; margin-bottom: .15rem; max-width: 880px;}
.badge {display:inline-block; padding:.32rem .7rem; border-radius:999px; background:rgba(255,255,255,.14); border:1px solid rgba(255,255,255,.25); font-weight:700; font-size:.82rem;}
.card {
    background: white;
    padding: 1.05rem 1.1rem;
    border-radius: 20px;
    border: 1px solid rgba(22,58,112,.11);
    box-shadow: 0 10px 28px rgba(15,23,42,.055);
    margin-bottom: .95rem;
}
.owner-card {
    min-height: 108px;
    background: linear-gradient(180deg, #FFFFFF 0%, #F8FBFF 100%);
    padding: 1rem 1.1rem;
    border-radius: 20px;
    border: 1px solid #DDE8F6;
    box-shadow: 0 8px 24px rgba(15,23,42,.045);
}
.owner-card b {color:#163A70;}
.muted {color: #64748B; font-size:.94rem;}
.kpi {
    border-radius: 22px;
    padding: 1rem 1.1rem;
    background: white;
    border: 1px solid #E1EAF6;
    box-shadow: 0 10px 24px rgba(15,23,42,.05);
}
.kpi-label {font-size:.82rem; color:#64748B; font-weight:700; text-transform:uppercase; letter-spacing:.04em;}
.kpi-value {font-size:1.5rem; font-weight:800; color:#0B1F3A; margin-top:.2rem;}
.kpi-sub {font-size:.88rem; color:#64748B; margin-top:.15rem;}
.pill {display:inline-block; padding:.36rem .76rem; border-radius:999px; font-weight:800; background:#EEF5FF; border:1px solid #D7E6FB; margin-right:.35rem;}
.warning-box {background:#FFF7E6; border:1px solid #FFD88A; color:#6B4300; padding:.9rem 1rem; border-radius:16px; margin:.7rem 0;}
.good-box {background:#ECFDF3; border:1px solid #A9EFC5; color:#14532D; padding:.9rem 1rem; border-radius:16px; margin:.7rem 0;}
.info-box {background:#EEF5FF; border:1px solid #D1E3FC; color:#163A70; padding:.9rem 1rem; border-radius:16px; margin:.7rem 0;}
.section-title {font-size:1.35rem; font-weight:850; color:#0B1F3A; margin:1.2rem 0 .65rem 0;}
.stButton > button {border-radius: 14px; font-weight:800; min-height: 3rem;}
[data-testid="stMetricValue"] {font-weight: 800;}
hr {margin: 1rem 0;}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def local_path(filename: str) -> str:
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), filename)


@st.cache_resource(show_spinner="Training the original workbook-based prediction engine...")
def load_system():
    excel_path = local_path(DATA_FILE)
    system = BuildingPredictor(excel_path)
    system.load_data()
    system.train(system.data.copy())
    return system


def fmt_money(v):
    return f"${float(v):,.0f}"


def fmt_days(v):
    return f"{float(v):,.1f} days"


def fmt_pct(v):
    return f"{float(v) * 100:.2f}%"


def display_label(col: str) -> str:
    special = {
        "gross_floor_area_m2": "Gross Floor Area (m²)",
        "avg_floor_plate_m2": "Average Floor Plate (m²)",
        "planned_unit_cost_per_m2": "Planned Unit Cost ($/m²)",
        "schedule_days_per_1000_m2": "Schedule Days per 1000 m²",
        "material_intensity_per_m2": "Material Intensity per m²",
        "labor_intensity_hr_per_m2": "Labor Intensity (hr/m²)",
        "seismic_zone_or_pga": "Seismic Zone / PGA",
    }
    return special.get(col, col.replace("_", " ").title())


def color_for_risk(risk):
    return {"Low": "#16A34A", "Medium": "#F59E0B", "High": "#DC2626"}.get(str(risk), "#475569")


def color_for_scenario(scenario):
    return {"Optimistic": "#16A34A", "Most Likely": "#2563EB", "Pessimistic": "#DC2626"}.get(str(scenario), "#475569")


def field_default(system, col):
    series = system.inputs_df[col]
    if col in system.numeric_columns:
        vals = pd.to_numeric(series, errors="coerce").dropna()
        if vals.empty:
            return 0.0
        return float(vals.median())
    mode = series.mode(dropna=True)
    return str(mode.iloc[0]) if not mode.empty else ""


def numeric_field(system, col, key):
    vals = pd.to_numeric(system.inputs_df[col], errors="coerce").dropna()
    default = float(vals.median()) if not vals.empty else 0.0
    lo = float(vals.min()) if not vals.empty else 0.0
    hi = float(vals.max()) if not vals.empty else 0.0
    is_int = bool(len(vals) and np.allclose(vals, np.round(vals)))
    step = 1 if is_int else 0.1
    fmt = "%d" if is_int else "%.2f"
    help_text = f"Workbook reference range: {lo:,.2f} to {hi:,.2f}. Values outside this range are allowed, but the model will show a reliability warning."
    val = st.number_input(display_label(col), value=int(round(default)) if is_int else float(round(default, 2)), step=step, format=fmt, key=key, help=help_text)
    return int(val) if is_int else float(val)


def categorical_field(system, col, key):
    opts = [str(x) for x in system.inputs_df[col].dropna().astype(str).unique().tolist()]
    if not opts:
        return ""
    default = str(field_default(system, col))
    idx = opts.index(default) if default in opts else 0
    return st.selectbox(display_label(col), opts, index=idx, key=key)


def build_project_form(system):
    st.markdown('<div class="section-title">Project Input Form</div>', unsafe_allow_html=True)
    st.markdown('<div class="info-box"><b>Important:</b> This form sends the same input variables used by the original Python model. Change several technical, environment, and resource fields to see stronger variation in risk, cost, and schedule outputs.</div>', unsafe_allow_html=True)

    basics = ["climate_zone", "building_use_type", "gross_floor_area_m2", "floors_count", "planned_cost", "planned_duration"]
    technical = ["complexity_level", "structural_system", "foundation_type", "soil_type", "seismic_zone_or_pga", "load_bearing_capacity"]
    environment = ["temperature", "humidity", "weather_condition", "air_quality_index", "equipment_utilization", "material_intensity_per_m2", "labor_intensity_hr_per_m2"]
    derived = ["avg_floor_plate_m2", "planned_unit_cost_per_m2", "schedule_days_per_1000_m2"]

    input_cols = set(system.input_columns)
    basics = [c for c in basics if c in input_cols]
    technical = [c for c in technical if c in input_cols]
    environment = [c for c in environment if c in input_cols]
    derived = [c for c in derived if c in input_cols]
    already = set(basics + technical + environment + derived)
    other = [c for c in system.input_columns if c not in already]

    with st.form("prediction_form"):
        project_id = st.text_input("Project ID", value=f"WEB_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
        auto_derived = st.checkbox("Auto-calculate derived planning fields from area, cost, duration, and floors", value=True, help="Recommended. This keeps unit-cost, schedule-intensity, and average floor plate consistent with your main project inputs.")

        tab1, tab2, tab3, tab4 = st.tabs(["1. Project Basics", "2. Technical & Site", "3. Environment & Resources", "4. Derived / Advanced"])
        values = {"project_id": project_id}

        def render_columns(cols, prefix):
            for i in range(0, len(cols), 2):
                c1, c2 = st.columns(2)
                for container, col in zip([c1, c2], cols[i:i+2]):
                    with container:
                        if col in system.numeric_columns:
                            values[col] = numeric_field(system, col, f"{prefix}_{col}")
                        else:
                            values[col] = categorical_field(system, col, f"{prefix}_{col}")

        with tab1:
            render_columns(basics, "basic")
        with tab2:
            render_columns(technical, "tech")
        with tab3:
            render_columns(environment, "env")
        with tab4:
            if auto_derived:
                st.markdown("The following model inputs will be calculated automatically after you submit:")
                st.write("- Average floor plate = gross floor area / floors")
                st.write("- Planned unit cost = planned cost / gross floor area")
                st.write("- Schedule days per 1000 m² = planned duration / gross floor area × 1000")
            else:
                render_columns(derived, "derived")
            if other:
                st.markdown("#### Other workbook input fields")
                render_columns(other, "other")

        submitted = st.form_submit_button("Run Real Model Prediction", type="primary", use_container_width=True)

    for col in system.input_columns:
        if col not in values:
            values[col] = field_default(system, col)

    if auto_derived:
        area = max(float(values.get("gross_floor_area_m2", 0) or 0), 1.0)
        floors = max(float(values.get("floors_count", 1) or 1), 1.0)
        if "avg_floor_plate_m2" in system.input_columns:
            values["avg_floor_plate_m2"] = area / floors
        if "planned_unit_cost_per_m2" in system.input_columns:
            values["planned_unit_cost_per_m2"] = float(values.get("planned_cost", 0) or 0) / area
        if "schedule_days_per_1000_m2" in system.input_columns:
            values["schedule_days_per_1000_m2"] = float(values.get("planned_duration", 0) or 0) / area * 1000.0

    ordered = {"project_id": values.get("project_id", f"WEB_{datetime.now().strftime('%Y%m%d_%H%M%S')}")}
    for col in system.input_columns:
        ordered[col] = values[col]
    return pd.DataFrame([ordered]), submitted


def fig_risk_gauge(score, title="Overall Risk Score"):
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=float(score),
        number={"suffix": "/100", "font": {"size": 34, "color": "#0B1F3A"}},
        title={"text": title, "font": {"size": 18, "color": "#0B1F3A"}},
        gauge={
            "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#64748B"},
            "bar": {"color": "#163A70"},
            "steps": [
                {"range": [0, 35], "color": "#DCFCE7"},
                {"range": [35, 70], "color": "#FEF3C7"},
                {"range": [70, 100], "color": "#FEE2E2"},
            ],
            "threshold": {"line": {"color": "#111827", "width": 4}, "thickness": 0.75, "value": float(score)},
        }
    ))
    fig.update_layout(height=315, margin=dict(l=20, r=20, t=58, b=12), paper_bgcolor="rgba(0,0,0,0)", font=dict(family="Arial"))
    return fig


def fig_probability(probabilities):
    preferred = ["Low", "Medium", "High"]
    labels = [x for x in preferred if x in probabilities] + [x for x in probabilities if x not in preferred]
    vals = [probabilities[x] * 100 for x in labels]
    colors = [color_for_risk(x) for x in labels]
    fig = go.Figure(go.Bar(x=labels, y=vals, marker_color=colors, text=[f"{v:.1f}%" for v in vals], textposition="outside"))
    fig.update_layout(title="Risk Probability Distribution", yaxis_title="Probability (%)", xaxis_title="Risk Level", height=350, margin=dict(l=20, r=20, t=55, b=20), paper_bgcolor="rgba(0,0,0,0)")
    fig.update_yaxes(range=[0, 105], gridcolor="#E5EAF2")
    return fig


def fig_overrun(out):
    labels = ["Cost Overrun", "Schedule Overrun"]
    vals = [out["cost_overrun_percentage"] * 100, out["schedule_overrun_percentage"] * 100]
    colors = [color_for_scenario(out["cost_scenario"]), color_for_scenario(out["time_scenario"])]
    fig = go.Figure(go.Bar(x=labels, y=vals, marker_color=colors, text=[f"{v:.2f}%" for v in vals], textposition="outside"))
    fig.add_hline(y=0, line_width=1, line_color="#94A3B8")
    fig.add_hline(y=10, line_width=1, line_dash="dash", line_color="#DC2626", annotation_text="Pessimistic threshold")
    fig.update_layout(title="Predicted Overrun Percentages", yaxis_title="Overrun (%)", height=350, margin=dict(l=20, r=20, t=55, b=20), paper_bgcolor="rgba(0,0,0,0)")
    fig.update_yaxes(gridcolor="#E5EAF2")
    return fig


def fig_risk_components(out):
    labels = ["Cost Risk", "Schedule Risk", "Overall Risk"]
    vals = [out["cost_risk_score"], out["schedule_risk_score"], out["risk_score"]]
    fig = go.Figure(go.Scatterpolar(r=vals + [vals[0]], theta=labels + [labels[0]], fill="toself", line_color="#163A70", fillcolor="rgba(46,134,222,.24)"))
    fig.update_layout(title="Risk Component Profile", polar=dict(radialaxis=dict(visible=True, range=[0, 100], gridcolor="#E5EAF2")), showlegend=False, height=385, margin=dict(l=28, r=28, t=62, b=28), paper_bgcolor="rgba(0,0,0,0)")
    return fig


def fig_cost_duration(out, raw_df):
    planned_cost = float(raw_df.iloc[0]["planned_cost"])
    planned_duration = float(raw_df.iloc[0]["planned_duration"])
    fig = go.Figure()
    fig.add_trace(go.Bar(name="Planned", x=["Cost", "Duration"], y=[planned_cost, planned_duration], marker_color="#94A3B8", text=[fmt_money(planned_cost), fmt_days(planned_duration)], textposition="outside"))
    fig.add_trace(go.Bar(name="Predicted Actual", x=["Cost", "Duration"], y=[out["actual_cost"], out["actual_duration"]], marker_color="#2E86DE", text=[fmt_money(out["actual_cost"]), fmt_days(out["actual_duration"])], textposition="outside"))
    fig.update_layout(title="Planned vs Predicted Actual Performance", barmode="group", height=360, margin=dict(l=20, r=20, t=55, b=20), paper_bgcolor="rgba(0,0,0,0)")
    return fig


def build_recommendations(result):
    out = result["predicted_outputs"]
    recs = []
    if out["cost_overrun_percentage"] > 0.10 or out["cost_scenario"] == "Pessimistic":
        recs.extend([
            "Prepare a stronger contingency budget and review high-cost work packages before contract execution.",
            "Check procurement lead time, material price volatility, and supplier capacity before major purchasing decisions.",
        ])
    elif out["cost_overrun_percentage"] <= 0:
        recs.append("Maintain the current cost strategy while documenting the assumptions that support the optimistic cost result.")
    else:
        recs.append("Maintain the planned budget baseline and track cost changes through weekly cost-control updates.")

    if out["schedule_overrun_percentage"] > 0.10 or out["time_scenario"] == "Pessimistic":
        recs.extend([
            "Update the schedule using CPM logic and focus on activities with low float or strong dependency risk.",
            "Increase coordination between labor, equipment, procurement, and site supervision teams.",
        ])
    elif out["schedule_overrun_percentage"] <= 0:
        recs.append("Protect the current schedule advantage by controlling late design changes and site coordination delays.")
    else:
        recs.append("Compare planned vs actual progress weekly and update the project baseline when deviations appear.")

    risk = out["risk_level"]
    if risk == "High":
        recs.extend([
            "Create a formal risk-response plan before construction starts and assign responsibility for each major risk.",
            "Use more frequent progress meetings, field reporting, and approval tracking because high risk exposure is predicted.",
        ])
    elif risk == "Medium":
        recs.append("Apply moderate risk monitoring, especially for the cost and schedule drivers identified by the system.")
    else:
        recs.append("The project appears relatively stable, but the prediction should still be checked against engineering judgment.")

    recs.append("Use the prediction as a decision-support result, not as a replacement for detailed engineering estimation.")
    return recs


def png_chart_bar(labels, values, title, ylabel, colors=None):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.2, 3.6), dpi=180)
    ax.bar(labels, values, color=colors)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=.25)
    for i, v in enumerate(values):
        ax.text(i, v + max(values + [1]) * 0.025, f"{v:.1f}", ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", bbox_inches="tight")
    plt.close(fig)
    buffer.seek(0)
    return buffer


def create_pdf_report(result, raw_df):
    from reportlab.lib.pagesizes import A4
    from reportlab.lib import colors
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import cm
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image as RLImage, PageBreak
    from reportlab.lib.enums import TA_CENTER

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, rightMargin=1.35*cm, leftMargin=1.35*cm, topMargin=1.1*cm, bottomMargin=1.1*cm)
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="TitleCenter", parent=styles["Title"], alignment=TA_CENTER, textColor=colors.HexColor("#163A70"), fontSize=18, leading=22))
    styles.add(ParagraphStyle(name="HeadBlue", parent=styles["Heading2"], textColor=colors.HexColor("#163A70"), fontSize=13, leading=16, spaceBefore=6, spaceAfter=6))
    styles.add(ParagraphStyle(name="SmallText", parent=styles["BodyText"], fontSize=8, leading=10))

    story = []
    logo_path = local_path(UNIVERSITY_LOGO)
    app_logo_path = local_path(APP_LOGO)
    if os.path.exists(logo_path):
        story.append(RLImage(logo_path, width=17.0*cm, height=9.5*cm))
    elif os.path.exists(app_logo_path):
        story.append(RLImage(app_logo_path, width=16.0*cm, height=3.8*cm))
    story.append(Paragraph("Building Project Prediction Report", styles["TitleCenter"]))
    story.append(Paragraph("A Data-Driven Integrated Risk Intelligence Framework for Predictive Construction Project Management", styles["BodyText"]))
    story.append(Spacer(1, .25*cm))

    meta = [
        ["Developed by", STUDENTS],
        ["Supervisor", SUPERVISOR],
        ["University", UNIVERSITY],
        ["Model version", APP_VERSION],
        ["Report generated", datetime.now().strftime("%Y-%m-%d %H:%M")],
    ]
    meta_table = Table(meta, colWidths=[4.2*cm, 12.3*cm])
    meta_table.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (0,-1), colors.HexColor("#EEF5FF")),
        ("TEXTCOLOR", (0,0), (-1,-1), colors.HexColor("#111827")),
        ("BOX", (0,0), (-1,-1), .5, colors.HexColor("#C7D7EE")),
        ("INNERGRID", (0,0), (-1,-1), .25, colors.HexColor("#DCE6F5")),
        ("VALIGN", (0,0), (-1,-1), "TOP"),
        ("FONTNAME", (0,0), (0,-1), "Helvetica-Bold"),
        ("FONTSIZE", (0,0), (-1,-1), 9),
        ("LEFTPADDING", (0,0), (-1,-1), 6),
        ("RIGHTPADDING", (0,0), (-1,-1), 6),
    ]))
    story.append(meta_table)
    story.append(Spacer(1, .35*cm))

    out = result["predicted_outputs"]
    story.append(Paragraph("1. Executive Prediction Summary", styles["HeadBlue"]))
    summary_rows = [
        ["Indicator", "Predicted value"],
        ["Predicted actual cost", fmt_money(out["actual_cost"])],
        ["Predicted actual duration", fmt_days(out["actual_duration"])],
        ["Cost overrun", f"{fmt_money(out['cost_overrun'])} ({fmt_pct(out['cost_overrun_percentage'])})"],
        ["Schedule deviation", f"{fmt_days(out['schedule_deviation'])} ({fmt_pct(out['schedule_overrun_percentage'])})"],
        ["Cost scenario", out["cost_scenario"]],
        ["Time scenario", out["time_scenario"]],
        ["Risk level", out["risk_level"]],
        ["Risk score", f"{out['risk_score']:.1f}/100"],
        ["Cost risk score", f"{out['cost_risk_score']:.1f}/100"],
        ["Schedule risk score", f"{out['schedule_risk_score']:.1f}/100"],
    ]
    table = Table(summary_rows, colWidths=[7.2*cm, 9.3*cm])
    table.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#163A70")),
        ("TEXTCOLOR", (0,0), (-1,0), colors.white),
        ("GRID", (0,0), (-1,-1), .25, colors.HexColor("#CBD5E1")),
        ("FONTNAME", (0,0), (-1,0), "Helvetica-Bold"),
        ("FONTSIZE", (0,0), (-1,-1), 9),
        ("BACKGROUND", (0,1), (-1,-1), colors.HexColor("#F8FAFC")),
    ]))
    story.append(table)
    story.append(Spacer(1, .28*cm))

    story.append(Paragraph("2. Visual Model Outputs", styles["HeadBlue"]))
    probs = result.get("risk_probabilities", {})
    prob_labels = [x for x in ["Low", "Medium", "High"] if x in probs]
    prob_values = [probs[x] * 100 for x in prob_labels]
    if prob_labels:
        story.append(RLImage(png_chart_bar(prob_labels, prob_values, "Risk Probability Distribution", "Probability (%)", [color_for_risk(x) for x in prob_labels]), width=16*cm, height=7.6*cm))
    story.append(RLImage(png_chart_bar(["Cost", "Schedule"], [out["cost_overrun_percentage"]*100, out["schedule_overrun_percentage"]*100], "Predicted Cost and Schedule Overrun", "Overrun (%)", [color_for_scenario(out["cost_scenario"]), color_for_scenario(out["time_scenario"])]), width=16*cm, height=7.6*cm))
    story.append(RLImage(png_chart_bar(["Cost Risk", "Schedule Risk", "Overall"], [out["cost_risk_score"], out["schedule_risk_score"], out["risk_score"]], "Risk Score Components", "Score / 100", ["#2E86DE", "#7C3AED", "#163A70"]), width=16*cm, height=7.6*cm))

    story.append(PageBreak())
    story.append(Paragraph("3. Main Cost and Schedule Drivers", styles["HeadBlue"]))
    story.append(Paragraph(f"<b>Cost primary cause:</b> {result.get('cost_primary_cause','')}", styles["BodyText"]))
    story.append(Paragraph(f"<b>Cost secondary cause:</b> {result.get('cost_secondary_cause','')}", styles["BodyText"]))
    story.append(Paragraph(f"<b>Schedule primary cause:</b> {result.get('schedule_primary_cause','')}", styles["BodyText"]))
    story.append(Paragraph(f"<b>Schedule secondary cause:</b> {result.get('schedule_secondary_cause','')}", styles["BodyText"]))
    story.append(Paragraph(result.get("result_reason_summary", ""), styles["BodyText"]))
    story.append(Spacer(1, .2*cm))

    flags = result.get("input_driven_flags", [])
    story.append(Paragraph("4. Input-Driven Risk Flags", styles["HeadBlue"]))
    if flags:
        for flag in flags:
            story.append(Paragraph(f"- {flag}", styles["BodyText"]))
    else:
        story.append(Paragraph("No strong input-driven risk flags were detected.", styles["BodyText"]))
    story.append(Spacer(1, .2*cm))

    warnings = result.get("input_warnings", [])
    story.append(Paragraph("5. Reliability Notes", styles["HeadBlue"]))
    if warnings:
        for w in warnings:
            story.append(Paragraph(f"- {w}", styles["BodyText"]))
        story.append(Paragraph("Values outside the workbook range should be interpreted carefully and reviewed by an engineer.", styles["BodyText"]))
    else:
        story.append(Paragraph("No major input range warnings were detected for the submitted project profile.", styles["BodyText"]))
    story.append(Spacer(1, .2*cm))

    story.append(Paragraph("6. Project Management Recommendations", styles["HeadBlue"]))
    for rec in build_recommendations(result):
        story.append(Paragraph(f"- {rec}", styles["BodyText"]))
    story.append(Spacer(1, .2*cm))

    story.append(Paragraph("7. Methodology Note", styles["HeadBlue"]))
    story.append(Paragraph(
        "The web application uses the original workbook-based Python prediction workflow. It loads the Inputs, Targets, and Outcome_Explanation sheets; trains the same machine-learning models; predicts cost overrun percentage, schedule overrun percentage, risk class, and risk scores; then calculates actual cost and duration from the entered planned values. The outputs are decision-support results and should be used together with professional engineering review.",
        styles["BodyText"]
    ))

    story.append(Paragraph("8. Input Project Profile", styles["HeadBlue"]))
    rows = [["Input variable", "Value"]]
    for k, v in raw_df.iloc[0].to_dict().items():
        rows.append([display_label(str(k)), str(round(v, 3)) if isinstance(v, float) else str(v)])
    input_table = Table(rows, colWidths=[7.2*cm, 9.3*cm], repeatRows=1)
    input_table.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#163A70")),
        ("TEXTCOLOR", (0,0), (-1,0), colors.white),
        ("GRID", (0,0), (-1,-1), .25, colors.HexColor("#CBD5E1")),
        ("FONTSIZE", (0,0), (-1,-1), 8),
        ("VALIGN", (0,0), (-1,-1), "TOP"),
    ]))
    story.append(input_table)

    doc.build(story)
    buffer.seek(0)
    return buffer.getvalue()


def show_header():
    left, right = st.columns([2.1, .9])
    with left:
        st.markdown(f"""
        <div class="hero">
            <span class="badge">{APP_VERSION}</span>
            <h1>🏗️ {APP_TITLE}</h1>
            <p>Academic-professional web application for predicting building project cost, duration, scenario, and risk level using the original Python workbook model.</p>
        </div>
        """, unsafe_allow_html=True)
    with right:
        if os.path.exists(local_path(APP_LOGO)):
            st.image(local_path(APP_LOGO), use_container_width=True)

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(f'<div class="owner-card"><b>Developed by</b><br>{STUDENTS.replace(";", "<br>")}</div>', unsafe_allow_html=True)
    with c2:
        st.markdown(f'<div class="owner-card"><b>Supervisor</b><br>{SUPERVISOR}</div>', unsafe_allow_html=True)
    with c3:
        st.markdown(f'<div class="owner-card"><b>University</b><br>{UNIVERSITY}</div>', unsafe_allow_html=True)

    with st.expander("How to use this application", expanded=True):
        st.markdown("""
        1. Fill in the project inputs under the four input tabs.
        2. Keep **Auto-calculate derived planning fields** enabled unless you specifically want to manually enter unit-cost and schedule-intensity indicators.
        3. Click **Run Real Model Prediction**.
        4. Review cost, duration, scenario, risk probability, risk scores, and driver explanations.
        5. Download the detailed PDF report for documentation or presentation.
        """)


def show_results(system, raw_df, result):
    out = result["predicted_outputs"]
    st.markdown('<div class="section-title">Executive Prediction Summary</div>', unsafe_allow_html=True)
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(f'<div class="kpi"><div class="kpi-label">Predicted actual cost</div><div class="kpi-value">{fmt_money(out["actual_cost"])}</div><div class="kpi-sub">Change: {fmt_money(out["cost_overrun"])}</div></div>', unsafe_allow_html=True)
    with k2:
        st.markdown(f'<div class="kpi"><div class="kpi-label">Predicted duration</div><div class="kpi-value">{fmt_days(out["actual_duration"])}</div><div class="kpi-sub">Deviation: {fmt_days(out["schedule_deviation"])}</div></div>', unsafe_allow_html=True)
    with k3:
        st.markdown(f'<div class="kpi"><div class="kpi-label">Risk level</div><div class="kpi-value" style="color:{color_for_risk(out["risk_level"])}">{out["risk_level"]}</div><div class="kpi-sub">Score: {out["risk_score"]:.1f}/100</div></div>', unsafe_allow_html=True)
    with k4:
        st.markdown(f'<div class="kpi"><div class="kpi-label">Scenarios</div><div class="kpi-value" style="font-size:1.05rem;"><span style="color:{color_for_scenario(out["cost_scenario"])}">{out["cost_scenario"]}</span><br><span style="color:{color_for_scenario(out["time_scenario"])}">{out["time_scenario"]}</span></div><div class="kpi-sub">Cost / Time</div></div>', unsafe_allow_html=True)

    st.markdown(f"""
    <div class="card">
    <b>Cost scenario:</b> <span class="pill" style="color:{color_for_scenario(out['cost_scenario'])}">{out['cost_scenario']}</span>
    <b>Time scenario:</b> <span class="pill" style="color:{color_for_scenario(out['time_scenario'])}">{out['time_scenario']}</span>
    <b>Risk level:</b> <span class="pill" style="color:{color_for_risk(out['risk_level'])}">{out['risk_level']}</span>
    <br><span class="muted">Scenario rule from the original Python model: Optimistic = overrun <= 0%, Most Likely = 0-10%, Pessimistic = more than 10%.</span>
    </div>
    """, unsafe_allow_html=True)

    warnings = result.get("input_warnings", [])
    if warnings:
        st.markdown('<div class="warning-box"><b>Reliability warnings:</b><br>' + "<br>".join([f"• {w}" for w in warnings]) + '</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="good-box"><b>No major input range warning detected.</b> The entered project values are generally consistent with the workbook ranges.</div>', unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(fig_risk_gauge(out["risk_score"]), use_container_width=True)
    with c2:
        st.plotly_chart(fig_probability(result.get("risk_probabilities", {})), use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        st.plotly_chart(fig_overrun(out), use_container_width=True)
    with c4:
        st.plotly_chart(fig_risk_components(out), use_container_width=True)

    st.plotly_chart(fig_cost_duration(out, raw_df), use_container_width=True)

    st.markdown('<div class="section-title">Cost and Schedule Driver Explanation</div>', unsafe_allow_html=True)
    e1, e2 = st.columns(2)
    with e1:
        st.markdown(f"""
        <div class="card">
        <h4>Cost Drivers</h4>
        <b>Primary:</b> {result.get('cost_primary_cause', '')}<br>
        <b>Secondary:</b> {result.get('cost_secondary_cause', '')}<br><br>
        <b>Cost overrun percentage:</b> {fmt_pct(out['cost_overrun_percentage'])}
        </div>
        """, unsafe_allow_html=True)
    with e2:
        st.markdown(f"""
        <div class="card">
        <h4>Schedule Drivers</h4>
        <b>Primary:</b> {result.get('schedule_primary_cause', '')}<br>
        <b>Secondary:</b> {result.get('schedule_secondary_cause', '')}<br><br>
        <b>Schedule overrun percentage:</b> {fmt_pct(out['schedule_overrun_percentage'])}
        </div>
        """, unsafe_allow_html=True)

    st.markdown("### Input-Driven Risk Flags")
    flags = result.get("input_driven_flags", [])
    if flags:
        for flag in flags:
            st.write("• " + flag)
    else:
        st.write("No strong input-driven risk flags were detected.")

    st.markdown('<div class="section-title">Project Management Recommendations</div>', unsafe_allow_html=True)
    for rec in build_recommendations(result):
        st.write("• " + rec)

    st.markdown('<div class="section-title">Methodology Note</div>', unsafe_allow_html=True)
    st.markdown("""
    The website version trains the same workbook-based model used in the Python file. It uses the Inputs, Targets, and Outcome_Explanation sheets, applies feature engineering, predicts cost and schedule overrun percentages, calculates actual cost and duration from planned values, and classifies risk level with probability outputs.
    """)

    with st.expander("Input Project Profile", expanded=False):
        profile = raw_df.T.reset_index()
        profile.columns = ["Input", "Value"]
        profile["Input"] = profile["Input"].map(display_label)
        st.dataframe(profile, use_container_width=True, hide_index=True)

    pdf_bytes = create_pdf_report(result, raw_df)
    st.download_button("Download Detailed PDF Report", data=pdf_bytes, file_name=f"building_prediction_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf", mime="application/pdf", use_container_width=True)


def run_model_self_check(system):
    st.markdown('<div class="section-title">Model Logic Self-Check</div>', unsafe_allow_html=True)
    st.caption("This section is only for verification. It proves the website is not using fixed demo outputs.")
    if st.button("Run two-case variation check"):
        low = system.inputs_df.iloc[[0]].copy()
        high = system.inputs_df.iloc[[0]].copy()
        high["project_id"] = "WEB_STRESS_TEST"
        for col, value in {
            "planned_cost": float(system.inputs_df["planned_cost"].quantile(.95)),
            "planned_duration": float(system.inputs_df["planned_duration"].quantile(.95)),
            "gross_floor_area_m2": float(system.inputs_df["gross_floor_area_m2"].quantile(.95)),
            "floors_count": float(system.inputs_df["floors_count"].quantile(.90)),
            "equipment_utilization": float(system.inputs_df["equipment_utilization"].quantile(.95)),
            "material_intensity_per_m2": float(system.inputs_df["material_intensity_per_m2"].quantile(.95)),
            "labor_intensity_hr_per_m2": float(system.inputs_df["labor_intensity_hr_per_m2"].quantile(.95)),
        }.items():
            if col in high.columns:
                high[col] = value
        for col, value in {"complexity_level":"Very High", "weather_condition":"Stormy", "seismic_zone_or_pga":"High"}.items():
            if col in high.columns:
                opts = [str(x) for x in system.inputs_df[col].dropna().astype(str).unique()]
                if value in opts:
                    high[col] = value
        r1 = system.predict(low)
        r2 = system.predict(high)
        rows = []
        for name, res in [("Workbook case", r1), ("Stress test case", r2)]:
            out = res["predicted_outputs"]
            rows.append({
                "Case": name,
                "Risk": out["risk_level"],
                "Cost scenario": out["cost_scenario"],
                "Time scenario": out["time_scenario"],
                "Cost overrun %": f"{out['cost_overrun_percentage']*100:.2f}%",
                "Schedule overrun %": f"{out['schedule_overrun_percentage']*100:.2f}%",
                "Risk score": f"{out['risk_score']:.1f}",
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


def main():
    system = load_system()
    show_header()
    raw_df, submitted = build_project_form(system)
    if submitted:
        with st.spinner("Running the original Python prediction logic..."):
            result = system.predict(raw_df)
        show_results(system, raw_df, result)
    else:
        st.markdown('<div class="section-title">Ready for Prediction</div>', unsafe_allow_html=True)
        st.write("Fill in the project data above and click **Run Real Model Prediction**. The dashboard will show cost, duration, risk probabilities, cost/schedule drivers, management recommendations, and a downloadable PDF report.")
        preview_cols = [c for c in ["project_id", "planned_cost", "planned_duration", "gross_floor_area_m2", "floors_count", "complexity_level", "weather_condition"] if c in raw_df.columns]
        st.dataframe(raw_df[preview_cols].rename(columns=display_label), use_container_width=True, hide_index=True)
    with st.expander("Developer / professor verification: model self-check", expanded=False):
        run_model_self_check(system)


if __name__ == "__main__":
    main()
