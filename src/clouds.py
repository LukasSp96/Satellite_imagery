# Satellite Imagery – synthetische Wolken für Sentinel-2 (auf ROHWERTE anwenden, vor der Normalisierung)
# Aufruf vom Projektordner aus:  python -m src.clouds   -> Beispielbild in outputs/figures/
import torch
import torch.nn.functional as F

# Ungefähre Wolken-Reflexion (×10000) für B02..B12: hell im Sichtbaren/NIR, dunkler im SWIR (Näherung)
CLOUD_VALUE = torch.tensor([7000, 7000, 7000, 7000, 7000, 7000, 7000, 7000, 5000, 3500],
                           dtype=torch.float32).view(-1, 1, 1)


def cloud_mask(coverage, h=120, w=120, seed=0, octaves=4, sharpness=20.0):
    """Weiche Wolkenmaske in [0,1] aus Fraktalrauschen mit ca. `coverage` Anteil Bedeckung.
    Gleicher Seed -> gleiche Maske. Bei gleichem Seed enthält eine höhere Bedeckung die niedrigere
    (die Wolken 'wachsen'), dadurch sind die Bedeckungsstufen direkt vergleichbar."""
    if coverage <= 0:
        return torch.zeros(h, w)
    if coverage >= 1:
        return torch.ones(h, w)
    g = torch.Generator().manual_seed(seed)
    noise = torch.zeros(1, 1, h, w)
    for o in range(octaves):
        s = 2 ** (o + 1)
        n = torch.rand(1, 1, s, s, generator=g)
        noise += F.interpolate(n, size=(h, w), mode='bicubic', align_corners=False) / 2 ** o
    noise = noise[0, 0]
    thr = torch.quantile(noise.flatten(), 1 - coverage)
    return torch.sigmoid((noise - thr) * sharpness)


def add_clouds(s2_raw, mask, opacity=1.0, shadow_shift=(6, 6), shadow_strength=0.6):
    """s2_raw: (10, H, W) Rohwerte, mask: (H, W) in [0,1].
    opacity < 1 -> dünne Wolken/Dunst. Schatten = verschobene Maske, die den Boden daneben abdunkelt."""
    mask = mask * opacity
    shadow = torch.roll(mask, shifts=shadow_shift, dims=(0, 1)) * (1 - mask)
    ground = s2_raw * (1 - shadow_strength * shadow)
    return (1 - mask) * ground + mask * CLOUD_VALUE


def random_clouds(s2_raw, max_coverage):
    """Für das Training: zufällige Bedeckung (0..max_coverage), Form, Dichte und Schattenrichtung."""
    coverage = torch.rand(1).item() * max_coverage
    seed = int(torch.randint(0, 2**31 - 1, (1,)))
    opacity = 0.5 + 0.5 * torch.rand(1).item()
    shift = tuple(torch.randint(-10, 11, (2,)).tolist())
    return add_clouds(s2_raw, cloud_mask(coverage, seed=seed), opacity, shift)


if __name__ == '__main__':
    import os
    import numpy as np
    import matplotlib.pyplot as plt
    from src.dataset import BigEarthNetDataset
    from src.paths import OUTPUT_DIR

    def show(ax, s2, title):
        rgb = s2[[2, 1, 0]].permute(1, 2, 0).numpy()          # B04, B03, B02
        ax.imshow(np.clip(rgb / 2500, 0, 1))                  # feste Skala -> alle Bilder vergleichbar
        ax.set_title(title, fontsize=8)
        ax.axis('off')

    x, _ = BigEarthNetDataset(split='validation', normalize=False)[0]
    coverages = [0, 0.25, 0.5, 0.75, 1.0]
    fig, axes = plt.subplots(2, 5, figsize=(16, 7))
    for ax, c in zip(axes[0], coverages):                     # Zeile 1: Auswertung (fester Seed)
        m = cloud_mask(c, seed=0)
        show(ax, add_clouds(x[:10], m), f'Auswertung: {c:.0%} Ziel / {(m > 0.5).float().mean():.0%} gemessen')
    torch.manual_seed(0)
    for i, ax in enumerate(axes[1]):                          # Zeile 2: zufällige Trainings-Wolken
        show(ax, random_clouds(x[:10], 1.0), f'Training: Zufallsbeispiel {i + 1}')
    fig.suptitle('Synthetische Wolken mit Schatten')
    os.makedirs(os.path.join(OUTPUT_DIR, 'figures'), exist_ok=True)
    fig.savefig(os.path.join(OUTPUT_DIR, 'figures', 'cloud_examples.png'), bbox_inches='tight')
    plt.show()