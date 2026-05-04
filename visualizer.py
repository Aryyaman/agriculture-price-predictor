import plotly.graph_objects as go
import numpy as np


def create_actual_vs_predicted_chart(y_test, predictions_dict, selected_model, test_indices):
    y_actual = list(np.array(y_test).flatten())
    x_vals = list(test_indices)
    preds = list(np.array(predictions_dict[selected_model]).flatten())

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=x_vals, y=y_actual,
        mode='lines+markers', name='Actual',
        line=dict(color='#3b82f6', width=2), marker=dict(size=4)
    ))
    fig.add_trace(go.Scatter(
        x=x_vals, y=preds,
        mode='lines+markers', name='Predicted',
        line=dict(color='#ef4444', width=2, dash='dash'), marker=dict(size=4)
    ))
    fig.update_layout(
        title=f'Actual vs Predicted (Test) — {selected_model}',
        xaxis_title='Time Index', yaxis_title='Price (₹/quintal)',
        template='plotly_dark',
        plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)',
        legend=dict(orientation='h', yanchor='bottom', y=-0.25, xanchor='center', x=0.5),
        margin=dict(l=20, r=20, t=50, b=20)
    )
    fig.update_traces(hovertemplate='Index: %{x}<br>Price: ₹%{y:.2f}<extra></extra>')
    return fig


def create_parity_plot(y_test, predictions_dict, selected_model):
    y_actual = list(np.array(y_test).flatten())
    preds = list(np.array(predictions_dict[selected_model]).flatten())

    min_val = min(min(y_actual), min(preds))
    max_val = max(max(y_actual), max(preds))

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=y_actual, y=preds,
        mode='markers',
        marker=dict(color='#3b82f6', size=8, opacity=0.7),
        name='Predictions',
        hovertemplate='Actual: ₹%{x:.2f}<br>Predicted: ₹%{y:.2f}<extra></extra>'
    ))
    fig.add_trace(go.Scatter(
        x=[min_val, max_val], y=[min_val, max_val],
        mode='lines', line=dict(color='#ef4444', dash='dash', width=2),
        name='Perfect Prediction'
    ))
    fig.update_layout(
        title='Parity Plot (Actual vs Predicted)',
        xaxis_title='Actual Price (₹/quintal)', yaxis_title='Predicted Price (₹/quintal)',
        template='plotly_dark',
        plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)',
        showlegend=True,
        margin=dict(l=20, r=20, t=50, b=70),
        annotations=[dict(
            x=0.5, y=-0.20, xref='paper', yref='paper',
            text='Points closer to the diagonal = better predictions. Red dashed = perfect.',
            showarrow=False, font=dict(size=12, color='#a0aec0')
        )]
    )
    return fig


def create_rmse_bar_chart(metrics_df):
    """Bar chart showing RMSE for all models with value labels. Best model highlighted green."""
    df = metrics_df.copy()
    df['RMSE'] = df['RMSE'].astype(float)
    df = df.sort_values('RMSE').reset_index(drop=True)

    colors = ['#10b981' if i == 0 else '#3b82f6' for i in range(len(df))]

    fig = go.Figure()
    for i, row in df.iterrows():
        fig.add_trace(go.Bar(
            x=[str(row['Model'])],
            y=[float(row['RMSE'])],
            name=str(row['Model']),
            marker_color=colors[i],
            text=[f"₹{row['RMSE']:.1f}"],
            textposition='outside',
            textfont=dict(size=13, color='white'),
            width=0.45
        ))

    y_max = float(df['RMSE'].max())
    fig.update_layout(
        title='RMSE Comparison — lower is better (🟢 best model)',
        xaxis_title='Model', yaxis_title='RMSE (₹/quintal)',
        template='plotly_dark',
        plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)',
        showlegend=False,
        margin=dict(l=20, r=20, t=60, b=60),
        xaxis=dict(tickfont=dict(size=13)),
        yaxis=dict(range=[0, y_max * 1.25])
    )
    return fig
