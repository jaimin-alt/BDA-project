import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
import joblib

device = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

print("Loading final_features.csv...")
df = pd.read_csv('final_features.csv')
df.fillna(0, inplace=True)

print("Sorting by product_id and order_date...")
df.sort_values(by=['product_id', 'order_date'], inplace=True)

features = [
    'lag_1', 'lag_3', 'lag_7',
    'rolling_avg_7d', 'rolling_avg_14d',
    'daily_revenue', 'order_count', 'avg_price',
    'day_of_week', 'month', 'is_weekend',
    'product_weight_g'
]
target = 'daily_qty'

print("Scaling data...")
scaler = joblib.load('feature_scaler.pkl')   # reuse scaler from LSTM training
target_scaler = joblib.load('target_scaler.pkl')

df[features] = scaler.transform(df[features])
df[[target]] = target_scaler.transform(df[[target]])

X, y = [], []
seq_len = 30

print(f"Creating {seq_len}-day chunks by grouping by product_id...")
grouped = df.groupby('product_id')

for product_id, group in grouped:
    group_len = len(group)
    if group_len <= seq_len:
        continue
    group_features = group[features].values
    group_target = group[target].values
    for i in range(group_len - seq_len):
        X.append(group_features[i:i+seq_len])
        y.append(group_target[i+seq_len])

X = np.array(X)
y = np.array(y)

print(f"Total training sequences generated: {len(X)}")


class DemandDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


dataset = DemandDataset(X, y)
dataloader = DataLoader(dataset, batch_size=64, shuffle=True)


class DemandGRU(nn.Module):
    """
    GRU (Gated Recurrent Unit) — a lighter, faster alternative to LSTM.
    No separate cell state; two gates (reset + update) vs LSTM's three.
    Often matches LSTM accuracy with fewer parameters.
    """
    def __init__(self, input_size, hidden_size, num_layers):
        super(DemandGRU, self).__init__()
        self.gru = nn.GRU(input_size, hidden_size, num_layers,
                          batch_first=True, dropout=0.1 if num_layers > 1 else 0)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.gru(x)
        out = self.fc(out[:, -1, :])   # last time-step output
        return out


input_size = len(features)
hidden_size = 64
num_layers = 2

model = DemandGRU(input_size, hidden_size, num_layers).to(device)
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

num_epochs = 10
print("Starting GRU training...")

for epoch in range(num_epochs):
    model.train()
    total_loss = 0
    for batch_X, batch_y in dataloader:
        batch_X, batch_y = batch_X.to(device), batch_y.to(device)
        optimizer.zero_grad()
        outputs = model(batch_X)
        loss = criterion(outputs.squeeze(), batch_y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    avg_loss = total_loss / len(dataloader)
    print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {avg_loss:.4f}')

print("Saving GRU model...")
torch.save(model.state_dict(), 'gru_model.pt')
print("Saved to gru_model.pt!")
