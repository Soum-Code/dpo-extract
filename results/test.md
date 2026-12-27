| System | Micro-F1 | Macro-F1 | Exact receipt | Invented | Parses | Schema valid |
|---|---|---|---|---|---|---|
| dpo-f16+grammar | 93.5 | 89.1 | 61.7 | 0.8 | 100.0 | 100.0 |
| sft-continued-f16+grammar | 93.4 | 89.6 | 65.7 | 0.8 | 100.0 | 100.0 |
| sft-f16+grammar | 92.7 | 88.0 | 64.0 | 0.8 | 100.0 | 100.0 |
| dpo+grammar | 92.5 | 87.6 | 60.3 | 0.8 | 100.0 | 100.0 |
| dpo | 92.3 | 87.4 | 60.3 | 0.8 | 99.7 | 99.3 |
| sft+grammar | 92.2 | 87.6 | 59.7 | 1.5 | 99.7 | 99.7 |
| sft | 91.8 | 87.4 | 59.7 | 1.5 | 99.0 | 99.0 |
| sft-continued+grammar | 91.8 | 86.9 | 61.3 | 1.6 | 99.7 | 99.7 |
| sft-continued | 91.8 | 87.1 | 61.3 | 1.6 | 99.0 | 98.7 |
| nuextract-text | 64.9 | 56.5 | 3.7 | 8.4 | 100.0 | 99.0 |
| nuextract+grammar | 55.4 | 42.9 | 3.3 | 13.2 | 99.0 | 99.0 |
| nuextract | 55.2 | 42.7 | 3.3 | 13.1 | 99.0 | 98.3 |
| base-3shot+grammar | 54.9 | 43.9 | 3.3 | 4.3 | 88.7 | 88.7 |
| base-3shot | 49.2 | 37.1 | 3.3 | 3.7 | 80.7 | 72.7 |

| Comparison (micro-F1) | Difference | 95% interval | Result |
|---|---|---|---|
| dpo+grammar minus sft-continued+grammar | +0.7 | -0.3 to +2.1 | no clear difference |
| dpo+grammar minus sft+grammar | +0.3 | -0.5 to +1.1 | no clear difference |
| sft-continued+grammar minus sft+grammar | -0.4 | -1.8 to +0.6 | no clear difference |
| sft+grammar minus base-3shot+grammar | +37.3 | +33.6 to +41.2 | better |
| sft+grammar minus nuextract-text | +27.4 | +24.8 to +30.0 | better |
| base-3shot+grammar minus base-3shot | +5.7 | +3.8 to +7.9 | better |
| sft+grammar minus sft | +0.4 | +0.0 to +1.1 | no clear difference |
| dpo+grammar minus dpo | +0.3 | +0.0 to +0.9 | no clear difference |
| sft+grammar minus sft-f16+grammar | -0.5 | -2.0 to +1.5 | no clear difference |
| dpo+grammar minus dpo-f16+grammar | -0.9 | -1.9 to -0.1 | worse |
| sft-continued+grammar minus sft-continued-f16+grammar | -1.6 | -2.9 to -0.4 | worse |
| dpo-f16+grammar minus sft-continued-f16+grammar | +0.1 | -0.9 to +1.2 | no clear difference |

13 receipts repeat the items and total of a training receipt.

Invented covers receipt-level totals only. Unreadable answers count as inventing nothing, so a low rate means little when few answers are valid.
