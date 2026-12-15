"""Radiometric and spatial texture features shared by training and inference."""
import numpy as np

CLASS_NAMES = (
    "Compact high rise", "Compact mid rise", "Compact low rise", "Open high rise",
    "Open mid rise", "Open low rise", "Lightweight low rise", "Large low rise",
    "Sparsely built", "Heavy industry", "Dense trees", "Scattered trees",
    "Bush or scrub", "Low plants", "Bare rock or paved", "Bare soil or sand", "Water",
)
CLASS_CODES = ("1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "A", "B", "C", "D", "E", "F", "G")
BANDS = {"s1": 8, "s2": 10}
MODES = ("radar", "optical", "fusion")


def optical_channels(raw):
    reflectance = np.asarray(raw, dtype=np.float32) * 0.0001
    blue, green, red = reflectance[:3]
    nir, swir = reflectance[6], reflectance[8]

    def ratio(a, b):
        return (a - b) / np.maximum(a + b, 1e-4)

    ndvi = ratio(nir, red)
    ndwi = ratio(green, nir)
    ndbi = ratio(swir, nir)
    evi = 2.5 * (nir - red) / np.maximum(1 + nir + 6 * red - 7.5 * blue, 0.1)
    return np.concatenate((reflectance, np.stack((ndvi, ndwi, ndbi, evi))))


def radar_channels(raw):
    raw = np.asarray(raw, dtype=np.float32)
    intensity = np.maximum(raw[4:6], 1e-7)
    decibels = 10 * np.log10(intensity)
    complex_power = np.maximum(np.stack((raw[0] ** 2 + raw[1] ** 2,
                                         raw[2] ** 2 + raw[3] ** 2)), 1e-7)
    corr = np.clip(np.hypot(raw[6], raw[7]) / np.sqrt(intensity[0] * intensity[1]), 0, 1)
    return np.concatenate((decibels, 10 * np.log10(complex_power),
                           np.stack((decibels[0] - decibels[1], corr))))


def texture(channels):
    flat = channels.reshape(channels.shape[0], -1)
    pooled = channels.reshape(channels.shape[0], 8, 4, 8, 4).mean(axis=(2, 4))
    robust = np.quantile(flat, (0.1, 0.5, 0.9), axis=1)
    gx = np.abs(np.diff(channels, axis=2)).mean(axis=(1, 2))
    gy = np.abs(np.diff(channels, axis=1)).mean(axis=(1, 2))
    coarse = np.mean(np.abs(np.diff(pooled, axis=1)), axis=(1, 2))
    return np.concatenate((flat.mean(axis=1), flat.std(axis=1), robust.ravel(),
                           gx, gy, coarse, pooled.std(axis=(1, 2)))).astype(np.float32)


def sensor_features(raw, sensor):
    if raw.shape != (BANDS[sensor], 32, 32) or not np.isfinite(raw).all():
        raise ValueError(f"Expected finite {BANDS[sensor]}×32×32 values for {sensor}")
    return texture(radar_channels(raw) if sensor == "s1" else optical_channels(raw))
