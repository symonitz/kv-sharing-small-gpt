

def lr_at(step:int, max_steps:int, peak_lr:float) -> float:
    warmup = int(max_steps * 0.08)
    percentile_80 = int(max_steps * 0.8)
    percentile_90 = int(max_steps * 0.9)
    if step < warmup:
        return peak_lr * (step + 1) / warmup

    if step < percentile_80:
        return peak_lr
    if step < percentile_90:
        return peak_lr * 0.316
    return peak_lr * 0.316 * 0.316

