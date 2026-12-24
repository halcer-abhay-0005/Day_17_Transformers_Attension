# Recurrence vs attention, same corpus and split

| model | params | val bpc | test bpc |
|---|---|---|---|
| LSTM h=64 | 37,184 | 2.776 | 2.976 |
| LSTM h=64 | 37,184 | 2.774 | 2.983 |
| LSTM h=64 | 37,184 | 2.812 | 3.000 |
| GRU h=64 | 28,928 | 2.736 | 2.932 |
| GRU h=64 | 28,928 | 2.762 | 2.913 |
| GRU h=64 | 28,928 | 2.728 | 2.904 |
| Transformer d=32 L=2 H=2 | 30,656 | 2.878 | 3.023 |
| Transformer d=64 L=2 H=2 | 110,400 | 2.743 | 2.905 |
