import pandas as pd

# Column names
columns = (
    ['unit', 'cycle', 'op1', 'op2', 'op3']
    + [f's{i}' for i in range(1, 22)]
)

# Load train dataset
train = pd.read_csv(
    'Dataset/train_FD001.txt',
    sep=r'\s+',
    header=None
)

train.columns = columns

# Find max cycle for each engine
max_cycles = train.groupby('unit')['cycle'].max()

# Merge with original dataframe
train = train.merge(
    max_cycles.rename('max_cycle'),
    on='unit'
)

# Calculate RUL
train['RUL'] = train['max_cycle'] - train['cycle']

# Remove helper column
train.drop('max_cycle', axis=1, inplace=True)

print(train[['unit', 'cycle', 'RUL']].head(20))

print("\nDataset Shape:")
print(train.shape)