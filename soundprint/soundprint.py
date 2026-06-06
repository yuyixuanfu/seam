"""
music-shape — 把音乐拆成形状，让AI和人都能读懂
=============================================
三层堆栈：
  1. 音符提取 (librosa pyin)
  2. 词曲对照 (LRC时间轴 × 音符密度 × 音区)
  3. 四维音色纹理 (Zacharakis框架: 亮度/纹理/质量/温度)

MIT协议 · Python 3.10+ · 不需要GPU · 不需要深度模型

用法:
  python music_shape.py song.mp3 [song.lrc]          # 提取音符+词曲对照
  python music_shape.py song.mp3 --timbre             # 四维音色纹理
  python music_shape.py song.mp3 song.lrc --full      # 全部三层

输出: JSON文件 + 终端可读的结构分析
"""
import json, os, sys, re
import numpy as np
import librosa

# ═══════════════════════════════════════════════
# 第一层：音符提取
# ═══════════════════════════════════════════════

def extract_notes(audio_path, sr=22050):
    """librosa pyin基频检测 → 音符列表"""
    y, _sr = librosa.load(audio_path, sr=sr)
    duration = len(y) / sr
    f0, voiced_flag, _ = librosa.pyin(y, fmin=librosa.note_to_hz('C1'),
                                       fmax=librosa.note_to_hz('C8'), sr=sr)
    onset_frames = librosa.onset.onset_detect(y=y, sr=sr, hop_length=512)

    import pretty_midi
    notes = []
    last_pitch, last_start = None, 0.0
    for onset in onset_frames:
        t = onset * 512 / sr
        idx = onset
        if idx < len(f0) and not np.isnan(f0[idx]):
            midi = round(librosa.hz_to_midi(f0[idx]))
            if 0 <= midi <= 127 and last_pitch is not None:
                notes.append({
                    "pitch": last_pitch,
                    "note_name": pretty_midi.note_number_to_name(last_pitch),
                    "start": round(last_start, 3),
                    "end": round(t, 3),
                    "duration": round(t - last_start, 3),
                })
            if 0 <= midi <= 127:
                last_pitch, last_start = midi, t
    if last_pitch is not None:
        notes.append({"pitch": last_pitch, "note_name": pretty_midi.note_number_to_name(last_pitch),
                       "start": round(last_start, 3), "end": round(duration, 3),
                       "duration": round(duration - last_start, 3)})
    return {"source": os.path.basename(audio_path), "duration_sec": round(duration, 1),
            "total_notes": len(notes), "notes": notes}

# ═══════════════════════════════════════════════
# 第二层：词曲对照
# ═══════════════════════════════════════════════

def parse_lrc(lrc_path):
    """解析LRC歌词文件——支持JSON格式和[mm:ss.ms]纯文本格式"""
    lyrics = []
    if not lrc_path or not os.path.exists(lrc_path):
        return lyrics
    with open(lrc_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line: continue
            try:
                j = json.loads(line)
                t = j.get('t', 0) / 1000
                text = ''.join(c.get('tx', '') for c in j.get('c', [])).strip()
                if text: lyrics.append({"t": t, "text": text})
            except:
                m = re.match(r'^\[(\d+):(\d+(?:\.\d+)?)\](.*)', line)
                if m:
                    t = int(m.group(1)) * 60 + float(m.group(2))
                    text = m.group(3).strip()
                    if text: lyrics.append({"t": t, "text": text})
    return lyrics

def align_lyrics(notes_data, lrc_data, window=8):
    """词曲对照——每个歌词时间点周围音符密度+音区"""
    notes = notes_data["notes"]
    result = []
    for l in lrc_data:
        t = l["t"]
        around = [n for n in notes if n["start"] >= t - window and n["start"] <= t + window]
        pitches = [n["pitch"] for n in around] if around else [0]
        result.append({
            "time_sec": round(t, 1), "text": l["text"],
            "note_count": len(around), "density": round(len(around) / window, 1),
            "avg_pitch": round(sum(pitches) / len(pitches)),
            "pitch_range": f"{min(pitches)}–{max(pitches)}"
        })
    return result

# ═══════════════════════════════════════════════
# 第三层：四维音色纹理
# ═══════════════════════════════════════════════

def _describe_brightness(c):
    if c > 3500: return "极亮", "像玻璃碎片、高音尖锐"
    if c > 2500: return "亮", "清晰、有光泽"
    if c > 1800: return "中等偏亮", "不刺但透"
    if c > 1200: return "中性", "不亮不暗"
    if c > 800:  return "暗", "包着绒布的光"
    if c > 500:  return "很暗", "沉在底下"
    return "极暗", "几乎没有高频"

def _describe_texture(flatness, irregularity):
    if flatness > 0.4:   return "粗粝", "噪声感明显、颗粒粗"
    if irregularity > 0.5: return "有纹理", "有起伏"
    if flatness > 0.25:  return "中等", "不糙不滑"
    if flatness > 0.15:  return "光滑", "谐波清晰"
    return "极纯", "几乎纯音"

def _describe_mass(spread):
    if spread > 2500: return "厚实", "层层叠、密度高"
    if spread > 1800: return "丰满", "有体量"
    if spread > 1200: return "中等", "不厚不薄"
    if spread > 700:  return "薄", "轻、透"
    return "极薄", "几乎没有重量"

def _describe_temperature(centroid, harmonic_ratio, low_mid):
    # 归一化质心到0-1（典型音乐500-4000）
    c_norm = min(1.0, max(0.0, (centroid - 500) / 3500))
    # 泛音"极纯"(>0.85) = 纯音合成器 = 冷。中等泛音(0.5-0.85) = 有机丰富 = 暖。
    richness = (1.0 - abs(harmonic_ratio - 0.7) / 0.3)  # 0.7为中心、离得越远越冷
    richness = max(0.0, min(1.0, richness))
    score = -c_norm * 0.45 + low_mid * 0.2 + richness * 0.35
    if score > 0.5:   return "温暖", "低频包裹、有机质感"
    if score > 0.25:  return "偏暖", "有人味"
    if score > 0.05:  return "中性", "不冷不暖"
    if score > -0.2:  return "偏冷", "有点金属味"
    return "冷", "合成器冷感"

def analyze_timbre(audio_path, step_sec=3):
    """高分辨率四维音色分析"""
    y, sr = librosa.load(audio_path, sr=22050)
    duration = len(y) / sr
    hop = int(step_sec * sr)
    slices = []
    prev = None
    for i in range(0, len(y), hop):
        chunk = y[i:i + hop]
        if len(chunk) < hop // 2: break
        t = round(i / sr, 1)
        S = np.abs(librosa.stft(chunk))
        centroid = float(np.mean(librosa.feature.spectral_centroid(S=S, sr=sr)[0]))
        flatness = float(np.mean(librosa.feature.spectral_flatness(S=S)[0]))
        irregularity = min(1.0, float(np.std(np.diff(S, axis=0))) / (np.mean(S) + 1e-8) / 100.0)
        spread = float(np.mean(librosa.feature.spectral_bandwidth(S=S, sr=sr)[0]))
        freqs = librosa.fft_frequencies(sr=sr)
        low_mid_mask = (freqs >= 150) & (freqs <= 400)
        low_mid = float(np.mean(S[low_mid_mask])) / (float(np.mean(S)) + 1e-8)
        harmonic_ratio = 1.0 - flatness
        brightness, bdesc = _describe_brightness(centroid)
        texture, tdesc = _describe_texture(flatness, irregularity)
        mass, mdesc = _describe_mass(spread)
        temperature, tmpdesc = _describe_temperature(centroid, harmonic_ratio, low_mid)
        delta = ""
        if prev:
            if abs(centroid - prev["c"]) > 300: delta += "▷变亮 " if centroid > prev["c"] else "▷变暗 "
            if abs(flatness - prev["f"]) > 0.08: delta += "▷变糙 " if flatness > prev["f"] else "▷变滑 "
            if abs(spread - prev["s"]) > 300: delta += "▷变厚 " if spread > prev["s"] else "▷变薄 "
        slices.append({"time": t, "brightness": brightness, "brightness_desc": bdesc,
                        "texture": texture, "texture_desc": tdesc, "mass": mass, "mass_desc": mdesc,
                        "temperature": temperature, "temperature_desc": tmpdesc,
                        "delta": delta.strip() if delta else "→", "centroid": centroid,
                        "flatness": flatness, "spread": spread})
        prev = {"c": centroid, "f": flatness, "s": spread}
    return {"source": os.path.basename(audio_path), "duration": duration,
            "step_sec": step_sec, "slices": slices}

# ═══════════════════════════════════════════════
# 输出
# ═══════════════════════════════════════════════

def print_notes_analysis(data):
    from collections import Counter
    d = data["duration_sec"]
    notes = data["notes"]
    pitches = [n["pitch"] for n in notes]
    names = [n["note_name"] for n in notes]
    common = Counter(names).most_common(5)
    print(f"\n{'='*50}\n  {data['source']}\n  {len(notes)} notes / {d:.0f}s ({d/60:.1f}min)\n{'='*50}")
    print(f"\n音域: {librosa.midi_to_note(min(pitches))} — {librosa.midi_to_note(max(pitches))}")
    print(f"最密音: {', '.join(f'{n}({c})' for n,c in common)}")
    bins = {}
    for n in notes:
        b = int(n["start"] // 10) * 10
        bins[b] = bins.get(b, 0) + 1
    if bins:
        mx = max(bins.values())
        print(f"\n密度 (notes/10s):")
        for b in sorted(bins):
            bar = "█" * (bins[b] * 40 // mx)
            print(f"  {b:3d}–{b+10:<3d}s: {bins[b]:3d} {bar}")

def print_lyric_alignment(alignment):
    print(f"\n{'='*40} 词曲对照 {'='*40}")
    for l in alignment:
        bar = "█" * min(30, l["note_count"] // 2)
        print(f"  [{l['time_sec']:.0f}s] {l['text']}")
        print(f"         音符:{l['note_count']:3d}  密度:{l['density']:.1f}/s  音区:{l['pitch_range']}  {bar}")

def print_timbre_analysis(timbre_data):
    print(f"\n{'='*40} 音色纹理 (每{timbre_data['step_sec']}s) {'='*40}")
    for sl in timbre_data["slices"]:
        bar = "█" * int(sl["spread"] / 80)
        print(f"  {sl['time']:.0f}s {sl['brightness']:5s} {sl['texture']:4s} {sl['mass']:4s} {sl['temperature']:4s} {bar}")

# ═══════════════════════════════════════════════
# 第四层：HPSS人声分离 + 乐器识别
# ═══════════════════════════════════════════════

def separate_hpss(audio_path, sr=22050):
    """HPSS谐波/打击分离——默认方案。返回谐波和打击分量。"""
    y, _sr = librosa.load(audio_path, sr=sr)
    S = np.abs(librosa.stft(y))
    H, P = librosa.decompose.hpss(S)
    return {"harmonic": H, "percussive": P, "y": y, "sr": sr, "S": S, "duration": len(y)/sr}

def track_vocal_melody(hpss_data, step_sec=0.1):
    """在谐波分量的人声频带(300-3000Hz)上追踪旋律线"""
    y_harmonic = librosa.istft(hpss_data["harmonic"])
    sr = hpss_data["sr"]
    # 带通滤波：人声频带
    from scipy.signal import butter, sosfilt
    sos = butter(4, [300, 3000], btype='band', fs=sr, output='sos')
    y_vocal_band = sosfilt(sos, y_harmonic)
    # 基频追踪
    f0, voiced, _ = librosa.pyin(y_vocal_band, fmin=librosa.note_to_hz('C3'),
                                  fmax=librosa.note_to_hz('C6'), sr=sr)
    # 提取旋律段——连续的有声段
    segments = []
    in_segment = False
    seg_start = 0.0
    last_pitch = None
    vibrato_rates = []
    for i in range(len(f0)):
        t = i * step_sec
        if not np.isnan(f0[i]) and voiced[i]:
            midi = librosa.hz_to_midi(f0[i])
            if not in_segment:
                seg_start = t
                in_segment = True
                last_pitch = midi
            else:
                # 检测颤音频率——相邻帧的音高摆动
                if last_pitch:
                    diff = abs(midi - last_pitch)
                    if 0.05 < diff < 2.0:
                        vibrato_rates.append(diff)
                last_pitch = midi
        else:
            if in_segment and t - seg_start > 0.1:
                avg_vibrato = np.mean(vibrato_rates) * (1/step_sec) if vibrato_rates else 0
                segments.append({
                    "start": round(seg_start, 2),
                    "end": round(t, 2),
                    "duration": round(t - seg_start, 2),
                    "avg_vibrato_hz": round(avg_vibrato, 1)
                })
                vibrato_rates = []
            in_segment = False
            last_pitch = None
    return {"segments": segments, "total_voiced": round(sum(s["duration"] for s in segments), 2)}

def identify_instruments(hpss_data):
    """在谐波分量子频带上匹配乐器规则"""
    S_harmonic = hpss_data["harmonic"]
    sr = hpss_data["sr"]
    freqs = librosa.fft_frequencies(sr=sr)

    # 七个子频带
    bands = {
        "极低频(20-80Hz)": (20, 80),
        "低频(80-250Hz)": (80, 250),
        "中低频(250-500Hz)": (250, 500),
        "中频(500-2000Hz)": (500, 2000),
        "人声带(300-3000Hz)": (300, 3000),
        "高频(2000-6000Hz)": (2000, 6000),
        "极高频(6000-16000Hz)": (6000, 16000),
    }

    # 每频带能量占比
    band_energy = {}
    total_energy = np.sum(S_harmonic)
    if total_energy == 0: total_energy = 1
    for name, (lo, hi) in bands.items():
        mask = (freqs >= lo) & (freqs <= hi)
        energy = float(np.sum(S_harmonic[mask]))
        band_energy[name] = round(energy / total_energy * 100, 1)

    # 简单乐器线索
    hints = []
    # 极低频有能量 → 可能有大鼓/低音提琴
    if band_energy["极低频(20-80Hz)"] > 5:
        hints.append("底鼓/低音提琴/管风琴")
    # 人声带有显著能量+中频突出 → 可能有人声
    vocal_ratio = band_energy["人声带(300-3000Hz)"] / (band_energy["低频(80-250Hz)"] + 0.1)
    if vocal_ratio > 1.5:
        hints.append("人声(显著)")
    # 极高频能量高 → 镲/三角铁/高频泛音
    if band_energy["极高频(6000-16000Hz)"] > 8:
        hints.append("镲/三角铁/高频打击")

    return {"band_energy": band_energy, "instrument_hints": hints}

# ═══════════════════════════════════════════════
# 第五层：情绪感知 (Thayer二维模型 + Russell坐标)
# ═══════════════════════════════════════════════

KEYS = ['C','C#','D','D#','E','F','F#','G','G#','A','A#','B']

EMOTION_REFERENCE = """
  Russell情绪环参考表 (Valence-Arousal 0-1):
  ┌──────────────┬──────────────┬──────────────────┐
  │ Valence      │ Arousal      │ 情绪             │
  ├──────────────┼──────────────┼──────────────────┤
  │ 0.7-1.0      │ 0.7-1.0      │ 兴奋/快乐         │
  │ 0.7-1.0      │ 0.0-0.3      │ 平静/满足         │
  │ 0.0-0.3      │ 0.7-1.0      │ 焦虑/愤怒         │
  │ 0.0-0.3      │ 0.0-0.3      │ 忧郁/悲伤         │
  │ 0.4-0.6      │ 0.4-0.6      │ 中性              │
  └──────────────┴──────────────┴──────────────────┘
  Arousal(唤醒度): BPM+亮度+纹理。高=激烈/快/亮，低=平静/慢/暗。
  Valence(愉悦度): 调性(大调偏正)+音量稳定性。高=正面/愉快，低=负面/悲伤。
  注: 学术基准(SOTA)在DEAM数据集上 valence ~0.87 Pearson R。
"""

def analyze_emotion(filepath):
    """
    Thayer二维情绪分析。返回 valence/arousal/quadrant/bpm/key。
    独立于音色纹理——不跟四维音色混在一起。
    """
    y, sr = librosa.load(filepath, sr=None)
    dur = len(y) / sr

    tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
    bpm = float(np.mean(tempo)) if hasattr(tempo, '__len__') else float(tempo)

    rms = librosa.feature.rms(y=y)[0]
    energy_var = float(rms.var())

    cent = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
    brightness = float(cent.mean())

    zcr = librosa.feature.zero_crossing_rate(y=y)[0]
    texture_zcr = float(zcr.mean())

    chroma = librosa.feature.chroma_cqt(y=y, sr=sr)
    key_idx = int(np.argmax(chroma.mean(axis=1)))

    # arousal: BPM + brightness + texture + energy
    arousal_bpm = min(1, max(0, (bpm - 60) / 120))
    arousal_bright = min(1, max(0, (brightness - 1000) / 5000))
    arousal_texture = min(1, max(0, texture_zcr * 10))
    arousal = round(arousal_bpm * 0.4 + arousal_bright * 0.3 + arousal_texture * 0.2 + energy_var * 5 * 0.1, 2)

    # valence: 多维度综合——调性+亮度+速度+BPM变化+频谱展宽
    major_keys = {0, 2, 4, 5, 7, 9, 11}
    valence_major = 0.7 if key_idx in major_keys else 0.25
    # 亮度——高频多的音乐偏积极（但太高了反而刺耳冷感）
    valence_bright = min(1, max(0, (brightness - 800) / 2000))
    if valence_bright > 0.7: valence_bright = 0.7 - (valence_bright - 0.7) * 1.5  # 太高反降
    # 速度——中速偏正、太慢太低、太快焦虑
    valence_tempo = min(1, max(0, (bpm - 50) / 70))  # 50=0, 120=1
    if bpm > 120: valence_tempo = max(0.5, 1 - (bpm - 120) / 60)  # 太快开始降
    # 展宽——宽的丰满感偏正
    spectral_spread = librosa.feature.spectral_bandwidth(y=y, sr=sr)[0]
    spread_mean = float(np.mean(spectral_spread))
    valence_full = min(1, max(0, (spread_mean - 500) / 2000))  # 厚实的偏正面
    # 加权合成
    valence = round(
        valence_major * 0.35 + valence_bright * 0.25 +
        valence_tempo * 0.20 + valence_full * 0.15 +
        max(0, 1 - energy_var * 10) * 0.05, 2
    )

    if valence >= 0.5 and arousal >= 0.5:
        quadrant = "兴奋/快乐"
    elif valence >= 0.5 and arousal < 0.5:
        quadrant = "平静/满足"
    elif valence < 0.5 and arousal >= 0.5:
        quadrant = "焦虑/愤怒"
    else:
        quadrant = "忧郁/悲伤"

    return {
        "file": filepath,
        "duration_s": round(dur),
        "bpm": round(bpm),
        "key": KEYS[key_idx],
        "brightness_hz": round(brightness),
        "valence": valence,
        "arousal": arousal,
        "quadrant": quadrant
    }

# ═══════════════════════════════════════════════
# 第六层：帧级情绪曲线 × 歌词对齐
# ═══════════════════════════════════════════════

def analyze_emotion_frames(filepath, frame_sec=0.5):
    """帧级情绪——每frame_sec秒算一次valence/arousal。返回时间序列。"""
    y, sr = librosa.load(filepath, sr=22050)
    hop = int(frame_sec * sr)
    frames = []
    major_keys = {0, 2, 4, 5, 7, 9, 11}
    for i in range(0, len(y) - hop, hop):
        chunk = y[i:i + hop]
        t = round(i / sr, 1)
        # 短窗口特征
        rms = float(np.sqrt(np.mean(chunk ** 2)))
        S = np.abs(librosa.stft(chunk, n_fft=min(1024, len(chunk))))
        cent = np.mean(librosa.feature.spectral_centroid(S=S, sr=sr)[0])
        zcr = np.mean(librosa.feature.zero_crossing_rate(chunk, frame_length=min(512, len(chunk)))[0])
        chroma = librosa.feature.chroma_cqt(y=chunk, sr=sr) if len(chunk) >= 4096 else None
        energy_var = float(np.var(rms)) if i > 0 else 0.01

        bpm_est = 115  # 默认——短窗口BPM不稳定
        arousal = min(1, max(0, (bpm_est - 60) / 120 * 0.4 + (cent / 5000) * 0.3 + (zcr * 10) * 0.2 + energy_var * 0.1))

        key_idx = int(np.argmax(chroma.mean(axis=1))) if chroma is not None and chroma.size > 0 else 5
        valence_major = 0.6 if key_idx in major_keys else 0.3
        valence = round(valence_major * 0.6 + max(0, 1 - energy_var * 10) * 0.4, 2)
        arousal = round(arousal, 2)

        frames.append({"t": t, "v": valence, "a": arousal})
    return frames


def align_emotion_lyrics(frames, lrc_data, window=5):
    """情绪曲线 × 歌词——每个歌词时间点前后window秒取valence/arousal均值"""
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
        result.append({
            "time": round(t, 1), "text": ly["text"],
            "valence": v_avg, "arousal": a_avg,
            "delta": v_delta, "direction": direction
        })
    return result


# ═══════════════════════════════════════════════
# 主入口
# ═══════════════════════════════════════════════

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    audio = sys.argv[1]
    lrc = None
    mode = "notes"
    for a in sys.argv[2:]:
        if a.endswith(".lrc"): lrc = a
        elif a == "--timbre": mode = "timbre"
        elif a == "--full": mode = "full"
        elif a == "--hpss": mode = "hpss"
        elif a == "--emotion": mode = "emotion"
        elif a == "--frames": mode = "frames"

    if mode in ("notes", "full"):
        notes_data = extract_notes(audio)
        out = os.path.splitext(audio)[0] + "_notes.json"
        with open(out, "w", encoding="utf-8") as f:
            json.dump(notes_data, f, ensure_ascii=False, indent=2)
        print_notes_analysis(notes_data)
        if lrc:
            lrc_data = parse_lrc(lrc)
            alignment = align_lyrics(notes_data, lrc_data)
            print_lyric_alignment(alignment)

    if mode in ("timbre", "full"):
        timbre_data = analyze_timbre(audio)
        out = os.path.splitext(audio)[0] + "_timbre.json"
        with open(out, "w", encoding="utf-8") as f:
            json.dump(timbre_data, f, ensure_ascii=False, indent=2)
        print_timbre_analysis(timbre_data)

    if mode in ("hpss", "full"):
        print(f"\n{'='*50}")
        print(f"  HPSS 人声分离 + 乐器识别")
        print(f"{'='*50}")
        hpss_data = separate_hpss(audio)
        vocals = track_vocal_melody(hpss_data)
        inst = identify_instruments(hpss_data)
        print(f"\n人声段数: {len(vocals['segments'])}")
        print(f"总有声时长: {vocals['total_voiced']}s")
        for seg in vocals["segments"][:5]:
            vib = f" 颤音{seg['avg_vibrato_hz']}Hz" if seg['avg_vibrato_hz'] > 0 else ""
            print(f"  {seg['start']}s–{seg['end']}s ({seg['duration']}s){vib}")
        print(f"\n频带能量分布:")
        for band, pct in inst["band_energy"].items():
            bar = "█" * int(pct / 2)
            print(f"  {band}: {pct}% {bar}")
        if inst["instrument_hints"]:
            print(f"\n乐器线索: {', '.join(inst['instrument_hints'])}")
        out = os.path.splitext(audio)[0] + "_hpss.json"
        with open(out, "w", encoding="utf-8") as f:
            json.dump({"vocals": vocals, "instruments": inst}, f, ensure_ascii=False, indent=2)

    if mode == "emotion":
        emo = analyze_emotion(audio)
        print(f"\n{'='*40} 情绪感知 (Thayer模型) {'='*40}")
        print(EMOTION_REFERENCE)
        print(f"\n  {os.path.basename(audio)}")
        print(f"  BPM: {emo['bpm']}  调性: {emo['key']}")
        print(f"  Valence(愉悦度): {emo['valence']:.2f}  Arousal(唤醒度): {emo['arousal']:.2f}")
        print(f"  象限: {emo['quadrant']}")
        out = os.path.splitext(audio)[0] + "_emotion.json"
        with open(out, "w", encoding="utf-8") as f:
            json.dump(emo, f, ensure_ascii=False, indent=2)

    if mode == "frames":
        frames = analyze_emotion_frames(audio)
        # 帧级曲线
        out = os.path.splitext(audio)[0] + "_frames.json"
        with open(out, "w", encoding="utf-8") as f:
            json.dump({"source": os.path.basename(audio), "frame_sec": 0.5, "frames": frames},
                      f, ensure_ascii=False, indent=2)
        print(f"\n{'='*40} 帧级情绪曲线 {'='*40}")
        print(f"  {os.path.basename(audio)}")
        print(f"  {len(frames)}帧 / 每0.5s")
        # 简单ASCII图——v/a范围
        v_vals = [f["v"] for f in frames]
        a_vals = [f["a"] for f in frames]
        print(f"  valence: {min(v_vals):.2f}–{max(v_vals):.2f} (均{sum(v_vals)/len(v_vals):.2f})")
        print(f"  arousal: {min(a_vals):.2f}–{max(a_vals):.2f} (均{sum(a_vals)/len(a_vals):.2f})")
        # LRC对齐
        if lrc:
            lrc_data = parse_lrc(lrc)
            aligned = align_emotion_lyrics(frames, lrc_data)
            out2 = os.path.splitext(audio)[0] + "_frames_lrc.json"
            with open(out2, "w", encoding="utf-8") as f:
                json.dump(aligned, f, ensure_ascii=False, indent=2)
            print(f"\n{'='*40} 情绪×歌词 {'='*40}")
            for a in aligned:
                vbar = "█" * int(a["valence"] * 20)
                print(f"  [{a['time']:.0f}s] {a['direction']} v={a['valence']:.2f} {vbar}")
                print(f"         {a['text']}")
