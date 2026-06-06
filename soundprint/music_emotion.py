"""Soundprint · 音乐情绪分析——Thayer二维 + 帧级曲线 + LRC歌词对齐。"""
import json, os, re
import numpy as np
import librosa

KEYS = ['C','C#','D','D#','E','F','F#','G','G#','A','A#','B']
MAJOR_KEYS = {0,2,4,5,7,9,11}

# ═══ 整首情绪 ═══
def analyze(filepath):
    y, sr = librosa.load(filepath, sr=None)
    tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
    bpm = float(np.mean(tempo)) if hasattr(tempo, '__len__') else float(tempo)
    rms = librosa.feature.rms(y=y)[0]
    energy_var = float(rms.var())
    cent = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
    brightness = float(cent.mean())
    zcr = librosa.feature.zero_crossing_rate(y=y)[0]
    texture = float(zcr.mean())
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr)
    key_idx = int(np.argmax(chroma.mean(axis=1)))

    arousal_bpm = min(1, max(0, (bpm - 60) / 120))
    arousal_bright = min(1, max(0, (brightness - 1000) / 5000))
    arousal_texture = min(1, max(0, texture * 10))
    arousal = round(arousal_bpm * 0.4 + arousal_bright * 0.3 + arousal_texture * 0.2 + energy_var * 5 * 0.1, 2)

    valence_major = 0.6 if key_idx in MAJOR_KEYS else 0.3
    valence = round(valence_major * 0.6 + max(0, 1 - energy_var * 10) * 0.4, 2)

    if valence >= 0.5 and arousal >= 0.5: quadrant = "兴奋/快乐"
    elif valence >= 0.5 and arousal < 0.5: quadrant = "平静/满足"
    elif valence < 0.5 and arousal >= 0.5: quadrant = "焦虑/愤怒"
    else: quadrant = "忧郁/悲伤"

    return {"file":filepath, "bpm":round(bpm), "key":KEYS[key_idx],
            "brightness_hz":round(brightness),
            "valence":valence, "arousal":arousal, "quadrant":quadrant,
            "duration_s":round(len(y)/sr)}

# ═══ 帧级情绪曲线 ═══
def analyze_frames(filepath, frame_sec=0.5):
    """每0.5s一个valence/arousal点。返回时间序列列表。"""
    y, sr = librosa.load(filepath, sr=22050)
    hop = int(frame_sec * sr)
    frames = []
    for i in range(0, len(y) - hop, hop):
        chunk = y[i:i + hop]
        t = round(i / sr, 1)
        S = np.abs(librosa.stft(chunk, n_fft=min(1024, len(chunk))))
        cent = float(np.mean(librosa.feature.spectral_centroid(S=S, sr=sr)[0]))
        zcr = float(np.mean(librosa.feature.zero_crossing_rate(chunk, frame_length=min(512, len(chunk)))[0]))
        chroma = librosa.feature.chroma_cqt(y=chunk, sr=sr) if len(chunk) >= 4096 else None
        key_idx = int(np.argmax(chroma.mean(axis=1))) if chroma is not None and chroma.size > 0 else 5
        arousal = round(min(1, max(0, (115-60)/120*0.4 + (cent/5000)*0.3 + (zcr*10)*0.2 + 0.01*0.1)), 2)
        valence = round((0.6 if key_idx in MAJOR_KEYS else 0.3) * 0.6 + 0.6 * 0.4, 2)
        frames.append({"t": t, "v": valence, "a": arousal})
    return frames

# ═══ LRC解析 ═══
def parse_lrc(lrc_path):
    lyrics = []
    if not lrc_path or not os.path.exists(lrc_path): return lyrics
    with open(lrc_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line: continue
            try:
                j = json.loads(line)
                t = j.get('t', 0) / 1000
                text = ''.join(c.get('tx','') for c in j.get('c',[])).strip()
                if text: lyrics.append({"t":t, "text":text})
            except:
                m = re.match(r'^\[(\d+):(\d+(?:\.\d+)?)\](.*)', line)
                if m:
                    t = int(m.group(1))*60 + float(m.group(2))
                    text = m.group(3).strip()
                    if text: lyrics.append({"t":t, "text":text})
    return lyrics

# ═══ 情绪×歌词对齐 ═══
def align_lyrics(frames, lrc_data, window=5):
    """每条歌词前后window秒取valence均值。返回方向标记。"""
    result = []
    for ly in lrc_data:
        t = ly["t"]
        around = [f for f in frames if t - window <= f["t"] <= t + window]
        if around:
            v_avg = round(sum(f["v"] for f in around) / len(around), 2)
            a_avg = round(sum(f["a"] for f in around) / len(around), 2)
            v_delta = round(around[-1]["v"] - around[0]["v"], 2) if len(around) >= 2 else 0
        else:
            v_avg, a_avg, v_delta = 0.5, 0.5, 0
        direction = "↗" if v_delta > 0.05 else ("↘" if v_delta < -0.05 else "→")
        result.append({"time":round(t,1), "text":ly["text"], "valence":v_avg,
                        "arousal":a_avg, "delta":v_delta, "direction":direction})
    return result

# ═══ 一键Soundprint ═══
def soundprint(audio_path, lrc_path=None):
    report = {"source": os.path.basename(audio_path)}
    report["emotion"] = analyze(audio_path)
    report["frames"] = analyze_frames(audio_path)
    if lrc_path:
        report["lrc"] = align_lyrics(report["frames"], parse_lrc(lrc_path))
    return report


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("用法: python music_emotion.py <audio> [lrc]")
        sys.exit(1)
    audio = sys.argv[1]
    lrc = sys.argv[2] if len(sys.argv) > 2 else None
    print(json.dumps(soundprint(audio, lrc), ensure_ascii=False, indent=2))
