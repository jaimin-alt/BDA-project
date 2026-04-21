import plotly.graph_objects as go

epochs = list(range(1, 11))

lstm_loss   = [0.6227, 0.3940, 0.3734, 0.3650, 0.3616, 0.3583, 0.3564, 0.3557, 0.3505, 0.3494]
bilstm_loss = [0.5597, 0.3899, 0.3730, 0.3660, 0.3606, 0.3582, 0.3538, 0.3536, 0.3480, 0.3446]
gru_loss    = [0.5594, 0.4015, 0.3867, 0.3784, 0.3725, 0.3661, 0.3630, 0.3615, 0.3599, 0.3581]

fig = go.Figure()

fig.add_trace(go.Scatter(
    x=epochs, y=lstm_loss, mode='lines+markers',
    name='LSTM', line=dict(color='#818cf8', width=3),
    marker=dict(size=9, symbol='circle'),
))
fig.add_trace(go.Scatter(
    x=epochs, y=bilstm_loss, mode='lines+markers',
    name='BiLSTM', line=dict(color='#c084fc', width=3),
    marker=dict(size=9, symbol='diamond'),
))
fig.add_trace(go.Scatter(
    x=epochs, y=gru_loss, mode='lines+markers',
    name='GRU', line=dict(color='#34d399', width=3),
    marker=dict(size=9, symbol='square'),
))

fig.update_layout(
    title=dict(text='Training Loss Convergence — LSTM vs BiLSTM vs GRU', font=dict(size=20, color='#e2e8f0')),
    xaxis=dict(title='Epoch', dtick=1, gridcolor='rgba(99,102,241,0.12)', color='#94a3b8'),
    yaxis=dict(title='MSE Loss', gridcolor='rgba(99,102,241,0.12)', color='#94a3b8'),
    paper_bgcolor='#0f0c29',
    plot_bgcolor='#0f0c29',
    font=dict(family='Inter, sans-serif', color='#94a3b8'),
    legend=dict(font=dict(size=14, color='#e2e8f0'), bgcolor='rgba(0,0,0,0)'),
    width=900, height=520,
)

fig.write_image('training_loss_comparison.png', scale=2)
fig.show()
print("Saved to training_loss_comparison.png")
