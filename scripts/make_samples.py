#!/usr/bin/env python3
"""Generate the bundled sample recordings (synthetic speech via eSpeak-NG + a synthetic song) together with
exact ground-truth transcripts/timestamps. Ground truth is used for (a) the offline demo STT and (b) evaluation.

    python scripts/make_samples.py            # writes samples/*.mp3 + samples/*.truth.json + samples/index.json
    python scripts/make_samples.py --long     # additionally builds a ~62 minute recording in samples/generated/

Requires: ffmpeg, espeak-ng (only needed to *regenerate* the samples – the generated files are committed).
"""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "samples"
SR = 22050

LECTURE = [
    ("Introduction to Machine Learning", [
        "Good morning everyone, and welcome to this lecture on machine learning.",
        "Today we will build a clear picture of what machine learning is and where it is used.",
        "Machine learning is a branch of artificial intelligence in which computers learn patterns from data instead of following hand written rules.",
        "A traditional program takes rules and data and produces answers, while a machine learning system takes data and answers and produces the rules.",
        "We will cover four things today: supervised learning, unsupervised learning, neural networks, and practical applications.",
    ]),
    ("Supervised Learning", [
        "Let us begin with supervised learning, which is the most common kind of machine learning.",
        "In supervised learning the training data contains examples together with the correct answers, which we call labels.",
        "The model studies the labeled examples and learns to make predictions for new examples that it has never seen.",
        "There are two main problems in this setting, classification and regression.",
        "Classification predicts a category, for example deciding whether an email is spam or not spam.",
        "Regression predicts a number, for example estimating the price of a house from its size and location.",
        "A typical spam filter might be trained on a dataset of ten thousand labeled emails, and it reaches about ninety five percent accuracy.",
        "The quality of the labels matters a great deal, because a model can only be as good as the data it learns from.",
    ]),
    ("Unsupervised Learning", [
        "Now we move to unsupervised learning, where the data has no labels at all.",
        "The goal here is to discover structure that is already hidden inside the data.",
        "The first technique is clustering, which groups similar items together, for example grouping customers with similar buying habits.",
        "The second technique is dimensionality reduction, which compresses many features into a few while keeping the important information.",
        "So what is the difference between clustering and classification?",
        "Classification needs labels that were given in advance, whereas clustering finds the groups by itself without any labels.",
        "Another question people often ask is how much data is enough for a model to work well.",
        "Honestly, that is an open question and we will not settle it in this lecture.",
    ]),
    ("Neural Networks", [
        "The third topic is neural networks, which are the engine behind modern deep learning.",
        "A neural network is made of layers of simple units called neurons, and each neuron combines its inputs using weights.",
        "The network learns by adjusting those weights with an algorithm called backpropagation, which reduces the prediction error step by step.",
        "Deep networks with many layers can recognise faces in photographs and translate speech from one language to another.",
        "Some researchers argue that neural networks are black boxes that cannot be explained.",
        "Others disagree and say that new explanation techniques make these models far easier to inspect.",
        "I think both sides have a point, so you should always validate a neural network carefully before trusting it.",
    ]),
    ("Practical Applications and Conclusions", [
        "Finally, let us look at practical applications of machine learning.",
        "Hospitals use it to detect diseases in medical images, banks use it to flag fraud, and online shops use it to recommend products.",
        "My recommendation is to start with a simple model first, and only move to a neural network when the simple model is not good enough.",
        "For the homework, please implement a linear regression model on the housing dataset and submit it by next Friday.",
        "I also recommend reading the book Pattern Recognition and Machine Learning by Christopher Bishop.",
        "To conclude, machine learning turns data into predictions, supervised methods need labels, unsupervised methods find structure, and neural networks power many modern systems.",
        "Thank you all for listening, and see you next week.",
    ]),
]
LECTURE_QA = [
    {"q": "What is machine learning?", "contains": ["branch of artificial intelligence"]},
    {"q": "What is the difference between classification and regression?", "contains": ["predicts a category", "predicts a number"]},
    {"q": "What accuracy did the spam filter reach?", "contains": ["ninety five percent"]},
    {"q": "What is the difference between clustering and classification?", "contains": ["Classification needs labels"]},
    {"q": "How does a neural network learn?", "contains": ["backpropagation"]},
    {"q": "What homework was assigned?", "contains": ["linear regression"]},
    {"q": "Which book was recommended?", "contains": ["Christopher Bishop"]},
    {"q": "What are the arguments about neural networks being black boxes?", "contains": ["black boxes", "Others disagree"]},
    {"q": "How much data is enough?", "contains": ["open question"]},
]

INTERVIEW = [
    ("Host", "Welcome to the show. Today we are talking about remote work, and I am joined by Doctor Rivera."),
    ("Guest", "Thank you for having me. I have studied remote teams for about ten years now."),
    ("Host", "Let us start with productivity. Do people really work better from home?"),
    ("Guest", "In my research, focused individual tasks improve at home, mostly because there are fewer interruptions."),
    ("Host", "But many managers say that collaboration suffers when everyone is remote."),
    ("Guest", "I disagree with that. Collaboration changes, it does not disappear, as long as teams agree on clear communication habits."),
    ("Host", "What is your advice for companies that are still undecided?"),
    ("Guest", "My recommendation is to run a three month pilot, measure the results, and then decide together with the employees."),
    ("Host", "And what about new employees who need mentoring?"),
    ("Guest", "That is the hardest part. New hires should spend their first month in the office with a dedicated mentor."),
    ("Host", "Thank you, Doctor Rivera. That was very helpful."),
    ("Guest", "My pleasure. Thank you for the conversation."),
]
INTERVIEW_VOICES = {"Host": ("en-us+m3", 140, 38), "Guest": ("en-us+f3", 150, 62)}

SPANISH = [
    ("La fotosíntesis", [
        "Hoy vamos a hablar de la fotosíntesis, el proceso mediante el cual las plantas producen su alimento.",
        "Las plantas absorben la luz del sol con una sustancia verde llamada clorofila.",
        "Con esa energía transforman el agua y el dióxido de carbono en glucosa y oxígeno.",
    ]),
    ("Importancia para la vida", [
        "La fotosíntesis es muy importante porque produce el oxígeno que respiramos.",
        "Además, las plantas son la base de casi todas las cadenas alimentarias del planeta.",
        "Para la próxima clase, lean el capítulo cinco del libro de biología.",
    ]),
]

SONG_LYRICS = {
    "verse1": ["The city lights are fading out tonight", "I carry all my dreams across the sea"],
    "chorus": ["We are the echo, we are the sound", "We rise again, we rise again"],
    "verse2": ["The morning finds me walking down the road", "The rhythm of my heart still leads me home"],
    "bridge": ["And if the world should fall apart", "I will hold the light inside my heart"],
}


# ------------------------------------------------------------------ helpers
def espeak(text: str, voice: str = "en-us", speed: int = 150, pitch: int = 50, amp: int = 120) -> np.ndarray:
    if not shutil.which("espeak-ng"):
        sys.exit("espeak-ng is required to regenerate samples (apt install espeak-ng)")
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "s.wav"
        subprocess.run(["espeak-ng", "-v", voice, "-s", str(speed), "-p", str(pitch), "-a", str(amp), "-w", str(f), text], check=True, capture_output=True)
        with wave.open(str(f)) as w:
            sr, n = w.getframerate(), w.getnframes()
            x = np.frombuffer(w.readframes(n), dtype=np.int16).astype(np.float32) / 32768
    if sr != SR:
        x = np.interp(np.linspace(0, len(x), int(len(x) * SR / sr), endpoint=False), np.arange(len(x)), x).astype(np.float32)
    return x


def write_wav(path: Path, x: np.ndarray) -> None:
    x = np.clip(x, -1, 1)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((x * 32767).astype(np.int16).tobytes())


def to_mp3(x: np.ndarray, out: Path, br: str = "64k") -> None:
    tmp = out.with_suffix(".tmp.wav")
    write_wav(tmp, x)
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(tmp), "-ac", "1", "-b:a", br, str(out)], check=True)
    tmp.unlink()


def build_speech(paras, voice="en-us", speed=150, lead=0.5, gap=0.35, para_gap=1.1, per_speaker=None):
    """paras: list[(title, [sentences])]. Returns audio, segments, topics."""
    t = lead
    chunks, segs, topics = [np.zeros(int(lead * SR), np.float32)], [], []
    for title, sents in paras:
        t0 = t
        for s in sents:
            x = espeak(s, voice, speed)
            segs.append({"start": round(t, 2), "end": round(t + len(x) / SR, 2), "text": s})
            chunks += [x, np.zeros(int(gap * SR), np.float32)]
            t += len(x) / SR + gap
        topics.append({"title": title, "start": round(t0, 2), "end": round(t - gap, 2)})
        chunks.append(np.zeros(int((para_gap - gap) * SR), np.float32))
        t += para_gap - gap
    return np.concatenate(chunks), segs, topics


def mark_qa(segs, qa):
    out = []
    for item in qa:
        idx = [i for i, s in enumerate(segs) if any(c.lower() in s["text"].lower() for c in item["contains"])]
        out.append({**item, "segments": idx})
    return out


def save(name: str, x: np.ndarray, truth: dict) -> None:
    mp3 = OUT / f"{name}.mp3"
    to_mp3(x, mp3)
    truth["file"] = mp3.name
    truth["sha1"] = hashlib.sha1(mp3.read_bytes()).hexdigest()
    (OUT / f"{name}.truth.json").write_text(json.dumps(truth, ensure_ascii=False, indent=1))
    print(f"  {mp3.name}: {len(x) / SR:.1f}s, {mp3.stat().st_size // 1024} KB, {len(truth.get('segments', []))} truth segments")


# ------------------------------------------------------------------ synthetic song
def midi(n): return 440.0 * 2 ** ((n - 69) / 12)


def tone(f, dur, harmonics=(1, .5, .25, .12), vol=.2):
    t = np.arange(int(dur * SR)) / SR
    y = sum(a * np.sin(2 * np.pi * f * (i + 1) * t) for i, a in enumerate(harmonics))
    env = np.minimum(1, t / 0.02) * np.exp(-t * 1.2 / max(dur, .1)) ** 0.5
    return (y * env * vol).astype(np.float32)


def kick(vol=.7):
    t = np.arange(int(.22 * SR)) / SR
    return (np.sin(2 * np.pi * (45 + 110 * np.exp(-t * 28)) * t) * np.exp(-t * 14) * vol).astype(np.float32)


def hat(vol=.12, rng=np.random.default_rng(3)):
    t = np.arange(int(.05 * SR)) / SR
    return (rng.standard_normal(len(t)) * np.exp(-t * 90) * vol).astype(np.float32)


def make_song():
    bpm = 100
    beat = 60 / bpm
    bar = 4 * beat
    prog_a = [57, 53, 48, 55]       # Am F C G (roots)
    prog_b = [50, 52, 50, 52]       # Dm E (bridge)
    sections = [("Intro", 4, prog_a, 0), ("Verse", 8, prog_a, 1), ("Chorus", 8, prog_a, 2), ("Verse", 8, prog_a, 1),
                ("Chorus", 8, prog_a, 2), ("Bridge", 4, prog_b, 1), ("Chorus", 8, prog_a, 3), ("Outro", 4, prog_a, 0)]
    total = sum(b for _, b, _, _ in sections) * bar
    mix = np.zeros(int((total + 3) * SR), np.float32)
    truth_sections, t = [], 0.0
    lyr_lines, vocal = [], []
    ctr = {"Verse": 0}
    for name, bars, prog, level in sections:
        t0 = t
        for b in range(bars):
            root = prog[b % len(prog)]
            tb = t + b * bar
            chord = [root + 12, root + 16 if name != "Verse" or True else root + 15, root + 19]
            if root in (57, 50):  # minor chords
                chord = [root + 12, root + 15, root + 19]
            for n in chord:
                x = tone(midi(n), bar, vol=.07 if level < 2 else .1)
                mix[int(tb * SR):int(tb * SR) + len(x)] += x
            x = tone(midi(root - 12), bar / 2, (1, .6, .3), vol=.16)
            for k in (0, 1):
                mix[int((tb + k * bar / 2) * SR):int((tb + k * bar / 2) * SR) + len(x)] += x
            if level >= 1:
                for k in range(4):
                    kx = kick() * (1 if level >= 2 else .6)
                    mix[int((tb + k * beat) * SR):int((tb + k * beat) * SR) + len(kx)] += kx
            if level >= 2:
                for k in range(8):
                    h = hat()
                    mix[int((tb + k * beat / 2) * SR):int((tb + k * beat / 2) * SR) + len(h)] += h
                arp = [root + 24, root + 31, root + 28, root + 31]
                for k in range(8):
                    x = tone(midi(arp[k % 4]), beat / 2, (1, .3), vol=.07 if level == 2 else .1)
                    mix[int((tb + k * beat / 2) * SR):int((tb + k * beat / 2) * SR) + len(x)] += x
        key = {"Verse": ("verse1", "verse2"), "Chorus": ("chorus",), "Bridge": ("bridge",)}.get(name)
        if key:
            lines = SONG_LYRICS[key[ctr["Verse"] % len(key)] if name == "Verse" else key[0]]
            if name == "Verse":
                ctr["Verse"] += 1
            for li, line in enumerate(lines):
                start = t + (li * 4 + (0.3)) * bar / (1 if name != "Chorus" else 1)
                start = t + li * (bars / len(lines)) * bar + 0.3
                v = espeak(line, "en-us", 105, 35, 140)
                v = v[: int((bars / len(lines)) * bar * SR * 0.95)]
                mix[int(start * SR):int(start * SR) + len(v)] += v * 1.4
                lyr_lines.append({"start": round(start, 2), "end": round(start + len(v) / SR, 2), "text": line, "section": name})
        t += bars * bar
        truth_sections.append({"label": name, "start": round(t0, 2), "end": round(t, 2)})
    fade = np.linspace(1, 0, int(2 * SR))
    mix[int(total * SR):int(total * SR) + len(fade)] *= fade[: len(mix[int(total * SR):int(total * SR) + len(fade)])]
    mix = mix[: int((total + 2) * SR)]
    mix = mix / (np.abs(mix).max() + 1e-9) * 0.9
    return mix, lyr_lines, truth_sections, bpm


def main() -> None:
    OUT.mkdir(exist_ok=True)
    print("Generating samples ...")
    # 1. lecture
    x, segs, topics = build_speech(LECTURE)
    save("lecture_intro_ml", x, {"title": "Introduction to Machine Learning (sample lecture)", "language": "en", "audio_type": "speech", "duration": round(len(x) / SR, 2),
                                 "segments": segs, "topics": topics, "qa": mark_qa(segs, LECTURE_QA)})
    # 1b. degraded lecture: background noise + a muted gap (for the 'incomplete information' test)
    rng = np.random.default_rng(7)
    y = x + rng.standard_normal(len(x)).astype(np.float32) * 0.02
    g0, g1 = int(segs[9]["start"] * SR), int(segs[10]["end"] * SR)
    y[g0:g1] = rng.standard_normal(g1 - g0).astype(np.float32) * 0.08
    segs_n = [s for i, s in enumerate(segs) if i not in (9, 10)]
    save("lecture_noisy_with_gap", y, {"title": "Noisy lecture with an unintelligible section", "language": "en", "audio_type": "speech", "duration": round(len(y) / SR, 2),
                                       "segments": segs_n, "topics": topics, "gap": [segs[9]["start"], segs[10]["end"]], "qa": []})
    # 2. interview, two voices
    t, chunks, isegs = 0.5, [np.zeros(int(.5 * SR), np.float32)], []
    for who, text in INTERVIEW:
        v, sp, pi = INTERVIEW_VOICES[who]
        a = espeak(text, v, sp, pi)
        isegs.append({"start": round(t, 2), "end": round(t + len(a) / SR, 2), "text": text, "speaker": who})
        chunks += [a, np.zeros(int(.6 * SR), np.float32)]
        t += len(a) / SR + .6
    x = np.concatenate(chunks)
    save("interview_remote_work", x, {"title": "Interview: Remote Work (two speakers)", "language": "en", "audio_type": "speech", "duration": round(len(x) / SR, 2),
                                      "segments": isegs, "speakers": ["Host", "Guest"], "topics": [], "qa": []})
    # 3. Spanish
    x, segs, topics = build_speech(SPANISH, voice="es", speed=140)
    save("clase_fotosintesis_es", x, {"title": "La fotosíntesis (clase en español)", "language": "es", "audio_type": "speech", "duration": round(len(x) / SR, 2),
                                       "segments": segs, "topics": topics, "qa": []})
    # 4. song
    mix, lyr, secs, bpm = make_song()
    save("song_echo", mix, {"title": "Echo (synthetic demo song)", "language": "en", "audio_type": "music", "duration": round(len(mix) / SR, 2),
                            "segments": [{"start": l["start"], "end": l["end"], "text": l["text"]} for l in lyr], "lyrics": lyr, "structure": secs, "tempo_bpm": bpm,
                            "key": "A minor", "topics": [], "qa": []})
    # index for offline STT
    idx = {}
    for f in OUT.glob("*.truth.json"):
        j = json.loads(f.read_text())
        idx[j["sha1"]] = f.name
    (OUT / "index.json").write_text(json.dumps(idx, indent=1))
    if "--long" in sys.argv:
        make_long()


def make_long(minutes: float = 62):
    """Concatenate the lecture repeatedly to get a >1h recording with exact ground truth (for the chunking/offset test)."""
    gen = OUT / "generated"
    gen.mkdir(exist_ok=True)
    base = json.loads((OUT / "lecture_intro_ml.truth.json").read_text())
    src = subprocess.run(["ffmpeg", "-v", "error", "-i", str(OUT / "lecture_intro_ml.mp3"), "-ac", "1", "-ar", str(SR), "-f", "s16le", "-"], capture_output=True).stdout
    x = np.frombuffer(src, np.int16).astype(np.float32) / 32768
    n = int(minutes * 60 / (len(x) / SR)) + 1
    segs, topics, off = [], [], 0.0
    for i in range(n):
        for s in base["segments"]:
            segs.append({**s, "start": round(s["start"] + off, 2), "end": round(s["end"] + off, 2)})
        for tp in base["topics"]:
            topics.append({**tp, "title": tp["title"], "start": round(tp["start"] + off, 2), "end": round(tp["end"] + off, 2)})
        off += len(x) / SR
    big = np.tile(x, n)
    mp3 = gen / "long_lecture_62min.mp3"
    to_mp3(big, mp3, "32k")
    truth = {"title": "Long lecture (62 min, repeated sample)", "language": "en", "audio_type": "speech", "duration": round(off, 2), "segments": segs, "topics": topics,
             "qa": [], "file": mp3.name, "sha1": hashlib.sha1(mp3.read_bytes()).hexdigest()}
    (gen / "long_lecture_62min.truth.json").write_text(json.dumps(truth))
    idx = json.loads((OUT / "index.json").read_text())
    idx[truth["sha1"]] = "generated/long_lecture_62min.truth.json"
    (gen / "index.json").write_text(json.dumps({truth["sha1"]: "long_lecture_62min.truth.json"}))
    print(f"  generated/{mp3.name}: {off / 60:.1f} min")


if __name__ == "__main__":
    main()
