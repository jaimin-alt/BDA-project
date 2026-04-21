import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
import joblib
import os

device = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

print("Loading final_features.csv...")
df = pd.read_csv('final_features.csv')

# Handle missing values if any
df.fillna(0, inplace=True)

print("Sorting by product_id and order_date...")
df.sort_values(by=['product_id', 'order_date'], inplace=True)

# Define exact requested features explicitly (ignoring missing ones like product_description_length)
features = [
    'lag_1', 'lag_3', 'lag_7',
    'rolling_avg_7d', 'rolling_avg_14d',
    'daily_revenue', 'order_count', 'avg_price',
    'day_of_week', 'month', 'is_weekend',
    'product_weight_g'
]
target = 'daily_qty'

print("Scaling data...")
scaler = StandardScaler()
df[features] = scaler.fit_transform(df[features])

target_scaler = StandardScaler()
df[[target]] = target_scaler.fit_transform(df[[target]])

X, y = [], []
seq_len = 30

print(f"Creating {seq_len}-day chunks by grouping by product_id...")
# Optimize grouping loop
grouped = df.groupby('product_id')

for product_id, group in grouped:
    group_len = len(group)
    if group_len <= seq_len:
        continue
        
    group_features = group[features].values
    group_target = group[target].values
    
    # Create chunks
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

class DemandBiLSTM(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers):
        super(DemandBiLSTM, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, bidirectional=True)
        self.fc = nn.Linear(hidden_size * 2, 1)
        
    def forward(self, x):
        out, _ = self.lstm(x)
        # Take the output from the final time step
        out = self.fc(out[:, -1, :])
        return out

input_size = len(features)
hidden_size = 64
num_layers = 2

model = DemandBiLSTM(input_size, hidden_size, num_layers).to(device)
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

num_epochs = 10
print("Starting training BiLSTM...")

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

print("Saving models and scalers...")
torch.save(model.state_dict(), 'bilstm_model.pt')
joblib.dump(scaler, 'feature_scaler.pkl')
joblib.dump(target_scaler, 'target_scaler.pkl')
print("Saved to bilstm_model.pt!")
