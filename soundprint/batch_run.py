"""批量跑四首歌的完整分析。输出JSON到analysis/目录。"""
import json, os, sys, io
sys.path.insert(0, r'C:\Users\84989\Desktop\chat')
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

from music_shape import (
    extract_notes, parse_lrc, align_lyrics,
    analyze_timbre, analyze_emotion, analyze_emotion_frames, align_emotion_lyrics,
    separate_hpss, track_vocal_melody, identify_instruments
)

OUT = r'C:\Users\84989\Desktop\soundprint\analysis'
os.makedirs(OUT, exist_ok=True)

SONGS = [
    {
        "name": "我爱你",
        "audio": r"D:/CloudMusic/超级市场 - 我爱你.mp3",
        "lrc": r"D:/CloudMusic/超级市场 - 我爱你.lrc"
    },
    {
        "name": "疼痛难忍",
        "audio": r"D:/CloudMusic/VipSongsDownload/超级市场 - 疼痛难忍.mp3",
        "lrc": r"D:/CloudMusic/VipSongsDownload/超级市场 - 疼痛难忍.lrc"
    },
    {
        "name": "花儿",
        "audio": r"D:/CloudMusic/VipSongsDownload/杭盖乐队 - 花儿.mp3",
        "lrc": r"D:/CloudMusic/VipSongsDownload/杭盖乐队 - 花儿.lrc"
    },
    {
        "name": "M8",
        "audio": r"D:/CloudMusic/VipSongsDownload/超级市场 - M8.mp3",
        "lrc": r"D:/CloudMusic/VipSongsDownload/超级市场 - M8.lrc"
    },
]

for s in SONGS:
    print(f"\n{'='*50}")
    print(f"  {s['name']} — {s['audio']}")
    print(f"{'='*50}")

    report = {"name": s["name"]}

    # Layer 1: Notes
    print("  [1/5] 音符提取...")
    notes = extract_notes(s["audio"])
    report["notes"] = {"duration_sec": notes["duration_sec"], "total_notes": notes["total_notes"]}

    # Layer 3: Timbre
    print("  [2/5] 音色纹理...")
    timbre = analyze_timbre(s["audio"])
    report["timbre"] = {"slices": len(timbre["slices"]),
                         "summary": {k: timbre["slices"][len(timbre["slices"])//2] if timbre["slices"] else {} for k in ["brightness","texture","mass","temperature"]}}

    # Layer 4: HPSS
    print("  [3/5] 人声分离...")
    hpss = separate_hpss(s["audio"])
    vocals = track_vocal_melody(hpss)
    inst = identify_instruments(hpss)
    report["hpss"] = {"vocal_segments": len(vocals["segments"]),
                       "total_voiced_s": vocals["total_voiced"],
                       "instrument_hints": inst["instrument_hints"]}

    # Layer 5: Emotion
    print("  [4/5] 情绪分析...")
    emo = analyze_emotion(s["audio"])
    report["emotion"] = emo

    # Layer 6: Frames + LRC
    if os.path.exists(s["lrc"]):
        print("  [5/5] 帧级情绪 × LRC...")
        frames = analyze_emotion_frames(s["audio"])
        lrc_data = parse_lrc(s["lrc"])
        aligned = align_emotion_lyrics(frames, lrc_data)
        report["frames"] = {"count": len(frames), "frame_sec": 0.5}
        report["lrc_aligned"] = aligned

    # Save
    out_path = os.path.join(OUT, f"{s['name']}_full.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"  -> {out_path}")

print(f"\n{'='*50}")
print("  全部跑完。")
