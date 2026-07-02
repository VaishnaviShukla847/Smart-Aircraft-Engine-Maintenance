import pandas as pd

# Column names
columns = (
    ['unit', 'cycle', 'op1', 'op2', 'op3']
    + [f's{i}' for i in range(1, 22)]
)

# Load training data
train = pd.read_csv(
    'Dataset/train_FD001.txt',
    sep=r'\s+',
    header=None
)

# Assign columns
train.columns = columns

print("\nShape:")
print(train.shape)

print("\nFirst 5 Rows:")
print(train.head())