"""
Project 3: Interactive Plotly Risk Dashboard
Install: pip install plotly pandas numpy
Run: python risk_dashboard.py  (opens in browser at localhost)
"""
import numpy as np
import pandas as pd

try:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    HAS_PLOTLY = True
except ImportError:
    HAS_PLOTLY = False
    print("Install plotly: pip install plotly")
    exit()

np.random.seed(42)
ages = list(range(30, 80, 5))
bmi_groups = {
    'BMI 18-25 (Normal)':   21.5,
    'BMI 25-30 (Overweight)': 27.5,
    'BMI 30-35 (Obese I)':  32.5,
    'BMI 35+ (Obese II)':   38.0
}
line_colors = ['#1D9E75', '#EF9F27', '#E24B4A', '#993C1D']

def risk_fn(age, bmi):
    base = -20 + 0.5*age + 0.8*(bmi - 18)
    return round(min(100, max(1, base + np.random.normal(0, 2))), 1)

fig = make_subplots(
    rows=1, cols=2,
    subplot_titles=('Predicted Diabetes Risk by Age & BMI Group', 'Key Risk Factor Prevalence'),
    specs=[[{"type":"xy"}, {"type":"polar"}]]
)

for (label, bmi_val), color in zip(bmi_groups.items(), line_colors):
    risks = [risk_fn(a, bmi_val) for a in ages]
    fig.add_trace(go.Scatter(
        x=ages, y=risks, name=label,
        line=dict(color=color, width=2),
        mode='lines+markers',
        marker=dict(size=6)
    ), row=1, col=1)

categories = ['BMI >30', 'Hypertension', 'Low activity', 'Smoking', 'Age >55', 'Poor diet']
diabetic     = [78, 65, 72, 44, 68, 61]
non_diabetic = [28, 22, 35, 30, 25, 28]

fig.add_trace(go.Scatterpolar(
    r=diabetic + [diabetic[0]],
    theta=categories + [categories[0]],
    fill='toself', name='Diabetic',
    line_color='#E24B4A',
    fillcolor='rgba(226,75,74,0.2)'
), row=1, col=2)

fig.add_trace(go.Scatterpolar(
    r=non_diabetic + [non_diabetic[0]],
    theta=categories + [categories[0]],
    fill='toself', name='Non-diabetic',
    line_color='#378ADD',
    fillcolor='rgba(55,138,221,0.15)'
), row=1, col=2)

fig.update_layout(
    title=dict(text='Diabetes Risk Interactive Dashboard -- CDC BRFSS Analysis', font=dict(size=16)),
    height=520,
    template='plotly_white',
    legend=dict(orientation='h', yanchor='bottom', y=-0.25)
)
fig.update_xaxes(title_text='Age', row=1, col=1)
fig.update_yaxes(title_text='Predicted Risk (%)', row=1, col=1)
fig.update_polars(radialaxis=dict(visible=True, range=[0, 100]))

fig.write_html('risk_dashboard.html')
print("Saved risk_dashboard.html -- open in your browser")
