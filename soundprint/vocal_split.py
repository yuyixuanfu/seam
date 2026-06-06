"""
人声分离——HPSS谐波/打击分离。
python vocal_split.py song.mp3
输出: song_vocals.wav + song_instrumental.wav

可选升级: pip install demucs → python vocal_split.py song.mp3 --demucs
"""
import sys, os, argparse
import librosa, soundfile
import numpy as np

def hpss_split(input_path, output_dir=None):
    """HPSS——谐波(人声+旋律) 打击(鼓+噪声)"""
    print(f"加载: {input_path}")
    y, sr = librosa.load(input_path, sr=None)
    print(f"  {len(y)/sr:.1f}s, {sr}Hz")

    print("分离中...")
    y_harm, y_perc = librosa.effects.hpss(y)

    out_dir = output_dir or os.path.dirname(input_path) or "."
    base = os.path.splitext(os.path.basename(input_path))[0]
    v_path = os.path.join(out_dir, f"{base}_vocals.wav")
    i_path = os.path.join(out_dir, f"{base}_instrumental.wav")

    soundfile.write(v_path, y_harm, sr)
    soundfile.write(i_path, y_perc, sr)
    print(f"人声: {v_path}")
    print(f"伴奏: {i_path}")
    return v_path, i_path

if __name__ == "__main__":
    p = argparse.ArgumentParser(description="人声分离")
    p.add_argument("input", help="输入音频文件")
    p.add_argument("-o", "--output", help="输出目录", default=None)
    p.add_argument("--demucs", action="store_true", help="使用demucs(需单独安装)")
    args = p.parse_args()

    if not os.path.exists(args.input):
        print(f"文件不存在: {args.input}")
        sys.exit(1)

    if args.demucs:
        os.system(f'python -m demucs --two-stems=vocals -o "{args.output or os.path.dirname(args.input)}" "{args.input}"')
    else:
        hpss_split(args.input, args.output)
