| System | Micro-F1 | Macro-F1 | Exact receipt | Invented | Parses | Schema valid |
|---|---|---|---|---|---|---|
| nuextract | 60.6 | 48.0 | 3.5 | 13.7 | 100.0 | 98.8 |
| nuextract+grammar | 60.2 | 47.8 | 3.5 | 13.7 | 100.0 | 100.0 |
| base-3shot+grammar | 55.9 | 48.8 | 3.5 | 5.8 | 95.3 | 95.3 |
| base-3shot | 52.6 | 43.3 | 2.3 | 5.8 | 89.5 | 83.7 |

| Comparison (micro-F1) | Difference | 95% interval | Result |
|---|---|---|---|
| base-3shot+grammar minus base-3shot | +3.3 | +1.2 to +6.0 | better |

6 receipts repeat the items and total of a training receipt.
