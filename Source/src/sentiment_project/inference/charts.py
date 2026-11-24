"""Plotly figures for captured inference tensors."""

import numpy as np
import plotly.graph_objects as go


COLORS = {"Negative": "#C46B32", "Positive": "#087D7B"}


def probability_chart(traces):
    figure = go.Figure()
    for trace in traces:
        figure.add_bar(name=trace.model, x=["Negative", "Positive"], y=trace.probabilities,
                       text=[f"{value:.1%}" for value in trace.probabilities], textposition="outside")
    figure.update_layout(barmode="group", yaxis_range=[0, 1.08], yaxis_title="Model probability",
                         xaxis_title=None, height=330, margin=dict(l=20, r=20, t=25, b=25),
                         legend_title_text="Checkpoint model")
    return figure


def embedding_heatmap(trace, name, token_limit=35, dimension_limit=40):
    values = trace.tensors[name][0].numpy()
    shown = values[:token_limit, :dimension_limit]
    figure = go.Figure(go.Heatmap(z=shown, x=list(range(shown.shape[1])),
                                  y=trace.tokens[:shown.shape[0]], colorscale="RdBu", zmid=0,
                                  colorbar_title="Value"))
    figure.update_layout(xaxis_title="Embedding dimension", yaxis_title="Token / character",
                         height=max(360, min(800, 28 * shown.shape[0])),
                         margin=dict(l=20, r=20, t=20, b=30))
    figure.update_yaxes(autorange="reversed")
    return figure


def attention_heatmap(trace, layer, head, token_limit=45):
    values = trace.tensors[f"Attention layer {layer}"][0, head - 1].numpy()
    shown = values[:token_limit, :token_limit]
    labels = trace.tokens[:shown.shape[0]]
    figure = go.Figure(go.Heatmap(z=shown, x=labels, y=labels,
                                  colorscale="Blues", zmin=0, zmax=float(values.max()),
                                  colorbar_title="Weight"))
    figure.update_layout(xaxis_title="Attended token", yaxis_title="Query token",
                         height=max(430, min(790, 30 * shown.shape[0])),
                         margin=dict(l=20, r=20, t=20, b=30))
    figure.update_yaxes(autorange="reversed")
    return figure


def hidden_state_heatmap(trace, dimension_limit=48, token_limit=80):
    values = trace.tensors["Hidden states by character"][0].numpy()
    shown = values[:token_limit, :dimension_limit]
    figure = go.Figure(go.Heatmap(z=shown, x=list(range(shown.shape[1])),
                                  y=list(range(1, shown.shape[0] + 1)), colorscale="RdBu",
                                  zmid=0, colorbar_title="Hidden value"))
    figure.update_layout(xaxis_title="Hidden dimension", yaxis_title="Character step",
                         height=430, margin=dict(l=20, r=20, t=20, b=30))
    figure.update_yaxes(autorange="reversed")
    return figure


def hidden_norm_chart(trace):
    values = trace.tensors["Hidden states by character"][0].numpy()
    norms = np.linalg.norm(values, axis=1)
    figure = go.Figure(go.Scatter(x=list(range(1, len(norms) + 1)), y=norms,
                                  mode="lines+markers", line_color="#087D7B"))
    figure.update_layout(xaxis_title="Character step", yaxis_title="Hidden-state L2 norm",
                         height=300, margin=dict(l=20, r=20, t=20, b=30))
    return figure
