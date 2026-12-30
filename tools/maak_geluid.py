#!/usr/bin/env python3
"""Maakt MP3-klanken met Piper (via sherpa-onnx 1.13.8) en controleert ze met Whisper small.

Gebruik:
  python tools/maak_geluid.py <deck-id> [--modellen /pad] [--uit tools/geluid] [--extra "tekst" ...]
Vereist: pip install sherpa-onnx==1.13.8 numpy lameenc
Modellen (uitgepakt in --modellen):
  vits-piper-nl_NL-ronnie-medium, vits-piper-nl_NL-pim-medium, sherpa-onnx-whisper-small
"""
import argparse, base64, json, re, sys, unicodedata
from pathlib import Path
import numpy as np, sherpa_onnx as so, lameenc

SNELHEDEN = [0.85, 0.8, 0.75, 0.7, 0.9, 0.95, 1.0]
STEMMEN = ["ronnie", "pim"]

def haal_teksten(html, deck_id):
    """Alle teksten die de app uitspreekt voor één deck: 'de kaas' en de voorbeeldzin."""
    m = re.search(r'\{id:"%s".*?kaarten:\[(.*?)\]\.map' % re.escape(deck_id), html, re.S)
    if not m:
        sys.exit("deck niet gevonden: " + deck_id)
    teksten = []
    for rij in re.finditer(r'\["([^"]+)","(de|het|)",(null|"[^"]*"),"[^"]+","([^"]+)"\]', m.group(1)):
        w, a, p, z = rij.groups()
        teksten += [(a + " " + w).strip(), z]
        if p != "null":
            teksten.append("Daar zijn twee " + p.strip('"') + ".")
    return list(dict.fromkeys(teksten))

def zin(t):
    t = t.strip()
    t = t[0].upper() + t[1:]
    return t if t[-1] in ".?!" else t + "."

def norm(t):
    t = unicodedata.normalize("NFD", t.lower().replace("'", ""))
    t = "".join(c for c in t if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9]+", " ", t).strip()

def tts(modellen, naam):
    d = Path(modellen) / f"vits-piper-nl_NL-{naam}-medium"
    cfg = so.OfflineTtsConfig(model=so.OfflineTtsModelConfig(vits=so.OfflineTtsVitsModelConfig(
        model=str(d / f"nl_NL-{naam}-medium.onnx"), tokens=str(d / "tokens.txt"),
        data_dir=str(d / "espeak-ng-data"), noise_scale=0.5, noise_scale_w=0.5), num_threads=2))
    return so.OfflineTts(cfg)

def maak_pcm(engine, tekst, snelheid):
    a = engine.generate(zin(tekst), sid=0, speed=snelheid)
    x = np.array(a.samples, dtype=np.float32)
    stil = np.zeros(int(0.1 * a.sample_rate), dtype=np.float32)
    x = np.concatenate([stil, x, stil])
    rms = float(np.sqrt(np.mean(x ** 2))) or 1.0
    x = np.clip(x * (0.1 / rms), -0.98, 0.98)  # gelijk volume (RMS)
    return x, a.sample_rate

def naar_mp3(x, sr):
    e = lameenc.Encoder()
    e.set_bit_rate(40); e.set_in_sample_rate(sr); e.set_channels(1); e.set_quality(2)
    return e.encode((x * 32767).astype(np.int16).tobytes()) + e.flush()

def herken(rec, x, sr):
    if sr != 16000:
        x = np.interp(np.linspace(0, len(x), int(len(x) * 16000 / sr), endpoint=False), np.arange(len(x)), x).astype(np.float32)
    s = rec.create_stream()
    s.accept_waveform(16000, x)
    rec.decode_stream(s)
    return s.result.text

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("deck"); ap.add_argument("--modellen", default="/tmp"); ap.add_argument("--uit", default="tools/geluid")
    ap.add_argument("--html", default="index.html"); ap.add_argument("--extra", nargs="*", default=[])
    o = ap.parse_args()
    basis = [] if o.deck == "app" else haal_teksten(Path(o.html).read_text(encoding="utf-8"), o.deck)  # "app" = losse teksten via --extra
    teksten = list(dict.fromkeys(basis + o.extra))
    print(len(teksten), "teksten")
    w = Path(o.modellen) / "sherpa-onnx-whisper-small"
    rec = so.OfflineRecognizer.from_whisper(encoder=str(w / "small-encoder.int8.onnx"), decoder=str(w / "small-decoder.int8.onnx"),
                                            tokens=str(w / "small-tokens.txt"), language="nl", task="transcribe", num_threads=2)
    engines = {n: tts(o.modellen, n) for n in STEMMEN}
    uit, mislukt, log = {}, [], {}
    for t in teksten:
        gevonden, h = None, ""
        for stem in STEMMEN:
            for v in SNELHEDEN:
                x, sr = maak_pcm(engines[stem], t, v)
                h = herken(rec, x, sr)
                if norm(h) == norm(t):
                    gevonden = (x, sr, stem, v, h); break
            if gevonden: break
        if gevonden:
            x, sr, stem, v, h = gevonden
            log[t] = {"stem": stem, "snelheid": v, "herkend": h}
        else:
            x, sr = maak_pcm(engines[STEMMEN[0]], t, SNELHEDEN[0])
            mislukt.append(t); log[t] = {"stem": STEMMEN[0], "snelheid": SNELHEDEN[0], "herkend": h, "MISLUKT": True}
        uit[t] = base64.b64encode(naar_mp3(x, sr)).decode()
        print("FAIL" if t in mislukt else "OK  ", t, "->", log[t]["herkend"], log[t]["stem"], log[t]["snelheid"], flush=True)
    Path(o.uit).mkdir(parents=True, exist_ok=True)
    Path(o.uit, f"{o.deck}.json").write_text(json.dumps(uit, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    Path(o.uit, f"{o.deck}.log.json").write_text(json.dumps(log, ensure_ascii=False, indent=1), encoding="utf-8")
    print("klaar:", len(uit), "klanken,", sum(len(b) for b in uit.values()) * 3 // 4, "bytes mp3,", len(mislukt), "mislukt")
    for t in mislukt: print("  luister:", t)

if __name__ == "__main__":
    main()
