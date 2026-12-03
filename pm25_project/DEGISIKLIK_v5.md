# v5 değişiklikleri (TRUBA'da koşan sürüm üzerine)
- `run_experiment.py`: her iş, test tahminlerini `<out>/preds/<etiket>.npz` olarak da yazar (JSON sonuçları ve metrikler aynı kalır; eğitim/ayar/epoch/eşik değişmedi).
- `slurm/preds.slurm`: 9 iş (naive + corr·tohum0·{lstm,gru}×{ensemble,mc_dropout,quantile,conformal}); çıktı `results_preds/` — mevcut `results/` klasörüne dokunmaz.
- `plot_from_preds.py`: güvenilirlik diyagramı, PIT, cost–loss eğrisi.
Not: yeniden koşu tohum sabit olsa da GPU/CPU ve sürüm farkıyla metriklerde küçük sapma verebilir; ana tablolar `results/` kalır, npz'den yalnız şekil üretilir.
