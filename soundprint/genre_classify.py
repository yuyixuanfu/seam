"""音乐风格分类——基于已有特征的轻量规则。十几类、不用模型。"""
import librosa, numpy as np

def classify(filepath, emotion=None):
    """返回最可能的风格标签+置信度。emotion=来自analyze()的dict，省一次加载。"""
    if emotion is None:
        from music_emotion import analyze
        emotion = analyze(filepath)

    y, sr = librosa.load(filepath, sr=22050)
    dur = len(y) / sr

    # 基础特征
    bpm = emotion["bpm"]
    brightness = emotion.get("brightness_hz", 2000)
    valence = emotion["valence"]
    arousal = emotion["arousal"]

    # 节奏特征——onset检测、2&4拍强调(雷鬼)
    onset_frames = librosa.onset.onset_detect(y=y, sr=sr, hop_length=512, units='frames')
    onset_times = onset_frames * 512 / sr
    beats_24 = sum(1 for t in onset_times if int(t * bpm / 60) % 4 in (1, 3))
    beats_13 = sum(1 for t in onset_times if int(t * bpm / 60) % 4 in (0, 2))
    reggae_score = (beats_24 / (beats_13 + 1)) if beats_13 > 0 else 0

    # 纹理——糙/滑
    zcr = librosa.feature.zero_crossing_rate(y=y)[0]
    roughness = float(zcr.mean())  # >0.1=糙(摇滚/金属), <0.03=纯(电子/古典)

    # 泛音率——用HPSS谐波/打击比
    S = np.abs(librosa.stft(y))
    H, P = librosa.decompose.hpss(S)
    harmonic_ratio = float(np.sum(H) / (np.sum(H) + np.sum(P) + 1e-8))
    # >0.7=原声/古典, <0.4=电子/合成器

    # 动态范围——RMS方差
    rms = librosa.feature.rms(y=y)[0]
    dynamic_range = float(rms.max() / (rms.mean() + 1e-8))  # >10=古典, <3=流行/电子

    # 节拍稳定性
    tempo, beats = librosa.beat.beat_track(y=y, sr=sr)
    beat_intervals = np.diff(beats)
    beat_stability = float(np.std(beat_intervals) / (np.mean(beat_intervals) + 1e-8))
    # >0.3=不规律(实验/即兴), <0.1=规律(流行/电子)

    # ── 分类规则 ──
    candidates = []

    # 电子: 纹理纯 + 泛音率中低 + 动态扁平
    if roughness < 0.06 and harmonic_ratio < 0.55 and dynamic_range < 4:
        candidates.append(("电子", 0.8))
    # 慢电子/氛围: 低唤醒 + BPM低中 + 偏暗或偏亮(不暖不冷)
    if harmonic_ratio < 0.65 and arousal < 0.45 and (brightness > 2800 or roughness < 0.06):
        candidates.append(("慢电子", 0.75))
    # 民谣/世界: 温暖 + 中速 + 原声泛音
    if harmonic_ratio > 0.55 and 70 <= bpm <= 140 and valence > 0.55:
        candidates.append(("民谣/世界", 0.75))
    # 民族/蒙古: 温暖 + 中速 + 原声泛音 + 高valence
    if harmonic_ratio > 0.5 and 80 <= bpm <= 140 and valence > 0.7 and roughness < 0.08:
        candidates.append(("民族/世界", 0.8))
    # 摇滚: 纹理粗 + BPM中高
    if roughness > 0.08 and 100 <= bpm <= 160:
        candidates.append(("摇滚", 0.7))
    # 金属: 极粗纹理 + 高BPM + 高亮度
    if roughness > 0.12 and bpm > 120 and brightness > 3500:
        candidates.append(("金属", 0.8))
    # 雷鬼: 2&4拍强调 + 中慢BPM。置信度随reggae_score增强
    if reggae_score > 0.9 and 55 <= bpm <= 110:
        candidates.append(("雷鬼", round(0.75 + min(0.15, (reggae_score - 0.9) * 1.5), 2)))
    # 嘻哈: 低BPM + 高纹理 + 低泛音
    if bpm < 105 and roughness > 0.06 and harmonic_ratio < 0.55:
        candidates.append(("嘻哈", 0.7))
    # 古典: 宽动态 + 原声泛音 + 低纹理
    if dynamic_range > 8 and harmonic_ratio > 0.7 and roughness < 0.05:
        candidates.append(("古典", 0.8))
    # 实验: 拍子不规律 或 极端值
    if beat_stability > 0.25 or (bpm < 50 or bpm > 200) or (brightness < 500 or brightness > 6000):
        candidates.append(("实验", 0.65))
    # 流行: 中等BPM + 稳定节拍 + 中低纹理
    if 85 <= bpm <= 140 and beat_stability < 0.15 and roughness < 0.07:
        candidates.append(("流行", 0.7))
    # 爵士: 中速 + 节拍不规律 + 原声泛音
    if 80 <= bpm <= 160 and 0.15 < beat_stability < 0.3 and harmonic_ratio > 0.6:
        candidates.append(("爵士", 0.6))
    # 氛围/环境: 极低BPM + 极宽动态 + 极低纹理
    if bpm < 80 and dynamic_range > 5 and roughness < 0.03:
        candidates.append(("氛围", 0.75))
    # 放克: 中速 + 节奏感强 + 中粗纹理
    if 90 <= bpm <= 130 and roughness > 0.05 and beat_stability < 0.2:
        candidates.append(("放克", 0.6))

    # 排序→置信度最高的
    candidates.sort(key=lambda x: -x[1])

    return {
        "genre": candidates[0][0] if candidates else "未知",
        "confidence": round(candidates[0][1], 2) if candidates else 0.0,
        "candidates": [(g, round(c, 2)) for g, c in candidates[:3]],
        "features": {
            "roughness": round(roughness, 4),
            "harmonic_ratio": round(harmonic_ratio, 2),
            "dynamic_range": round(dynamic_range, 1),
            "beat_stability": round(beat_stability, 2),
            "reggae_score": round(reggae_score, 2)
        }
    }


if __name__ == "__main__":
    import sys, json
    from music_emotion import analyze
    path = sys.argv[1] if len(sys.argv) > 1 else input("音频路径: ")
    emo = analyze(path)
    r = classify(path, emo)
    print(json.dumps(r, ensure_ascii=False, indent=2))
