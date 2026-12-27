| System | Micro-F1 | Macro-F1 | Exact receipt | Invented | Parses | Schema valid |
|---|---|---|---|---|---|---|
| dpo+grammar | 91.7 | 86.7 | 62.8 | 1.5 | 100.0 | 100.0 |
| dpo | 91.7 | 86.7 | 62.8 | 1.5 | 100.0 | 100.0 |
| sft-f16+grammar | 91.6 | 87.5 | 65.1 | 1.1 | 100.0 | 100.0 |
| dpo-f16+grammar | 91.2 | 86.1 | 60.5 | 1.1 | 100.0 | 100.0 |
| sft+grammar | 90.8 | 86.0 | 64.0 | 2.0 | 100.0 | 100.0 |
| sft-continued-f16+grammar | 90.7 | 85.8 | 64.0 | 1.1 | 100.0 | 100.0 |
| sft | 90.6 | 86.0 | 64.0 | 2.0 | 98.8 | 98.8 |
| sft-continued+grammar | 89.7 | 84.9 | 59.3 | 2.2 | 100.0 | 100.0 |
| sft-continued | 89.7 | 84.9 | 59.3 | 2.2 | 100.0 | 100.0 |
| nuextract-text | 66.8 | 58.6 | 2.3 | 10.0 | 100.0 | 98.8 |
| nuextract | 60.6 | 48.0 | 3.5 | 13.7 | 100.0 | 98.8 |
| nuextract+grammar | 60.2 | 47.8 | 3.5 | 13.7 | 100.0 | 100.0 |
| base-3shot+grammar | 55.9 | 48.8 | 3.5 | 5.8 | 95.3 | 95.3 |
| base-3shot | 52.6 | 43.3 | 2.3 | 5.8 | 89.5 | 83.7 |
| base-0shot+grammar | 36.9 | 35.9 | 0.0 | 12.6 | 87.2 | 87.2 |
| base-0shot | 0.0 | 0.0 | 0.0 | 0.0 | 93.0 | 0.0 |

| Comparison (micro-F1) | Difference | 95% interval | Result |
|---|---|---|---|
| dpo+grammar minus sft-continued+grammar | +2.0 | +0.1 to +4.9 | better |
| dpo+grammar minus sft+grammar | +0.8 | -1.5 to +4.0 | no clear difference |
| sft-continued+grammar minus sft+grammar | -1.2 | -2.7 to +0.2 | no clear difference |
| sft+grammar minus base-3shot+grammar | +34.9 | +30.1 to +39.7 | better |
| sft+grammar minus nuextract-text | +24.1 | +18.7 to +29.3 | better |
| base-3shot+grammar minus base-3shot | +3.3 | +1.2 to +6.0 | better |
| sft+grammar minus sft | +0.2 | +0.0 to +0.8 | no clear difference |
| dpo+grammar minus dpo | +0.0 | +0.0 to +0.0 | no clear difference |
| sft+grammar minus sft-f16+grammar | -0.7 | -2.9 to +1.3 | no clear difference |
| dpo+grammar minus dpo-f16+grammar | +0.5 | -1.1 to +2.1 | no clear difference |
| sft-continued+grammar minus sft-continued-f16+grammar | -1.0 | -2.3 to +0.0 | no clear difference |
| dpo-f16+grammar minus sft-continued-f16+grammar | +0.5 | -0.9 to +2.4 | no clear difference |

6 receipts repeat the items and total of a training receipt.

Invented covers receipt-level totals only. Unreadable answers count as inventing nothing, so a low rate means little when few answers are valid.
