"""Agent 1 – Audio Processing & Transcription (plus the separate music-analysis path)."""
from __future__ import annotations

import math
import re
from pathlib import Path

from .. import config, db
from ..llm.base import ProviderUnavailable
from ..tools.registry import ToolError
from ..utils import fmt_ts, lang_name, norm_lang
from .base import Agent, Ctx, TaskError
from .common import corrections_hint

SPEECH_T, MUSIC_T = 0.62, 0.30


class AudioAgent(Agent):
    id = "audio"
    name = "Audio & Transcription Agent"
    role = "Validates audio, splits long files, transcribes with timestamps, detects language / speech-vs-music, separates speakers, analyses music."
    handlers = {"validate_audio": "validate", "transcribe": "transcribe", "diarize": "diarize", "music_analysis": "music"}

    # ------------------------------------------------------------------ validate + profile
    def validate(self, ctx: Ctx) -> dict:
        rec = ctx.rec
        path = rec["stored_path"]
        if not Path(path).exists():
            raise TaskError("The stored audio file is missing.")
        try:
            meta = ctx.tools.call("audio_probe", path=path)
        except ToolError as e:
            raise TaskError(str(e)) from e
        if meta["duration"] > config.settings.max_duration_s:
            raise TaskError(f"This recording is {meta['duration'] / 3600:.1f} h long; the limit is {config.settings.max_duration_s / 3600:.0f} h.")
        if meta["duration"] < 0.5:
            raise TaskError("The recording is shorter than half a second.")
        ctx.progress(0.2)
        chk = ctx.tools.call("audio_check", path=path, header_duration=meta["duration"])
        issues: list[str] = []
        if not chk["ok"]:
            raise TaskError("The file is corrupted and could not be decoded. " + ("; ".join(chk["errors"][:1]) if chk["errors"] else ""))
        if chk["truncated"]:
            issues.append(f"The file appears truncated: only {fmt_ts(chk['decoded_duration'])} of {fmt_ts(meta['duration'])} could be decoded.")
            meta["duration"] = chk["decoded_duration"]
        elif chk["n_errors"]:
            issues.append(f"{chk['n_errors']} decoding warning(s); the audio may contain damaged frames.")
        ctx.progress(0.45)
        prof = ctx.tools.call("audio_profile", path=path)
        if prof["snr_db"] is not None and prof["snr_db"] < 12:
            issues.append(f"Low signal-to-noise ratio (≈{prof['snr_db']} dB): heavy background noise may reduce transcription accuracy.")
        elif prof["snr_db"] is not None and prof["snr_db"] < 24:
            issues.append(f"Noticeable background noise (≈{prof['snr_db']} dB signal-to-noise): some words may be missed or marked unclear.")
        if prof["loudness_db"] is not None and prof["loudness_db"] < -45:
            issues.append("The recording is very quiet; some speech may be missed.")
        if prof["clipping"] > 0.01:
            issues.append("Audio clipping detected (distorted peaks).")
        sp = prof["speechiness"]
        audio_type = "speech" if sp >= SPEECH_T else "music" if sp <= MUSIC_T else "mixed"
        decision = f"signal heuristics: speech-likeness {sp:.2f} → {audio_type}"
        language, lang_conf, vocals = None, None, None
        if audio_type != "speech":
            # decision needing evidence: let the speech model look at a short excerpt to see whether there are vocals / speech
            ctx.log("decision", f"Audio looks {audio_type}-like ({sp:.2f}); probing with speech-to-text to check for vocals", level="info")
            vocals, language, probe_info = self._probe_vocals(ctx, path, meta["duration"], prof)
            if vocals is True:
                audio_type = "music" if sp < 0.5 else "mixed"
                decision += f"; vocals/speech found in probe ({probe_info})"
            elif vocals is False:
                audio_type = "music"
                decision += f"; no vocals found in probe ({probe_info}) → instrumental"
            else:
                decision += "; probe unavailable – keeping heuristic decision"
        ctx.progress(0.9)
        prof_small = {k: v for k, v in prof.items() if k not in ("window_scores", "window_starts_s")}
        opts = {**(rec.get("options") or {}), "has_vocals": True if audio_type in ("speech", "mixed") else vocals, "quality_issues": issues, "type_decision": decision}
        if language:
            opts["probe_language"] = language
        db.update_recording(ctx.rec_id, duration=meta["duration"], format=meta["format"], sample_rate=meta["sample_rate"], channels=meta["channels"], bitrate=meta["bitrate"],
                            size_bytes=meta["size_bytes"], audio_type=audio_type, audio_profile={**prof_small, "codec": meta["codec"]}, options=opts, status="processing",
                            status_detail="Audio validated")
        for i in issues:
            ctx.warn(i)
        return {"summary": f"{meta['format'].upper()} · {fmt_ts(meta['duration'])} · {meta['sample_rate']} Hz · classified as {audio_type}", "audio_type": audio_type, "issues": issues, "decision": decision}

    def _probe_vocals(self, ctx: Ctx, path: str, duration: float, prof: dict) -> tuple[bool | None, str | None, str]:
        starts = prof.get("window_starts_s") or [0]
        picks = [starts[len(starts) // 3], starts[2 * len(starts) // 3]] if len(starts) > 2 else starts[:1]
        words, secs, lps, nsp, lang = 0, 0.0, [], [], None
        for k, st in enumerate(picks):
            st = max(0.0, min(st, max(0.0, duration - 25)))
            out = str(config.settings.data_dir / "tmp" / f"probe_{ctx.rec_id}_{k}.mp3")
            try:
                f = ctx.tools.call("audio_extract", path=path, start=st, end=min(duration, st + 25), out=out)["path"]
                res = ctx.tools.call("speech_to_text", path=f, hint={"source": path, "offset": st})
            except ToolError as e:
                ctx.log("warning", f"vocal probe unavailable: {e}", level="warn")
                return None, None, "probe failed"
            finally:
                Path(out).unlink(missing_ok=True)
                Path(out.replace(".mp3", ".flac")).unlink(missing_ok=True)
            lang = lang or res.get("language")
            secs += 25
            for s in res["segments"]:
                if (s.get("no_speech_prob") or 0) < 0.6:
                    words += len(s["text"].split())
                    if s.get("avg_logprob") is not None:
                        lps.append(s["avg_logprob"])
                nsp.append(s.get("no_speech_prob") or 0)
        rate = words / max(secs, 1)
        ok = rate >= 0.5 and (not lps or sum(lps) / len(lps) > -1.1)
        return ok, norm_lang(lang), f"{words} words in {int(secs)} s"

    # ------------------------------------------------------------------ transcription
    def transcribe(self, ctx: Ctx) -> dict:
        rec = ctx.rec
        opts = dict(rec.get("options") or {})
        path, dur = rec["stored_path"], float(rec["duration"] or 0)
        if opts.get("has_vocals") is False:
            db.replace_segments(ctx.rec_id, [])
            db.update_recording(ctx.rec_id, language=rec.get("language"), status_detail="Instrumental recording – no lyrics or speech found", options={**opts, "transcribed": True})
            ctx.warn("No vocals or speech were detected, so there is no transcript (instrumental recording).")
            return {"summary": "Instrumental recording – no speech/lyrics to transcribe", "segments": 0, "instrumental": True}
        target = config.settings.chunk_seconds
        out_dir = str(config.settings.data_dir / "chunks" / ctx.rec_id)
        try:
            chunks = ctx.tools.call("audio_split", path=path, duration=dur, target=float(target), out_dir=out_dir)
        except ToolError as e:
            raise TaskError(f"Could not prepare the audio for transcription: {e}") from e
        ctx.log("decision", f"{fmt_ts(dur)} of audio → {len(chunks)} chunk(s) of ≤{target // 60} min cut at silences; original offsets are preserved", level="info")
        forced = opts.get("language") or None
        language = forced
        lang_votes: dict[str, float] = {}
        all_segs: list[dict] = []
        gaps: list[tuple[float, float]] = []
        prompt = corrections_hint(ctx.rec_id)[:600] or None
        try:
            for ci, ch in enumerate(chunks):
                ctx.progress(0.05 + 0.85 * ci / len(chunks))
                segs, lang_c = self._transcribe_chunk(ctx, ch, path, language or opts.get("probe_language"), prompt, gaps, depth=0)
                if lang_c:
                    lang_votes[lang_c] = lang_votes.get(lang_c, 0) + (ch["end"] - ch["start"])
                if not language and lang_c:
                    language = lang_c
                    ctx.log("decision", f"Language detected on first chunk: {lang_name(lang_c)} – reusing it for the remaining chunks for consistency", level="info")
                for s in segs:
                    s["chunk"] = ch["index"]
                all_segs += segs
        finally:
            for ch in chunks:
                Path(ch["path"]).unlink(missing_ok=True)
            try:
                Path(out_dir).rmdir()
            except OSError:
                pass
        if not all_segs or all(x.get("kind") == "gap" for x in all_segs):
            if gaps:
                raise TaskError("Transcription failed for the whole recording (speech service unavailable). Try again later.", retriable=True)
            db.replace_segments(ctx.rec_id, [])
            raise TaskError("No speech could be recognised in this recording.")
        final = self._postprocess(all_segs, music=(rec["audio_type"] == "music"))
        unclear: list[tuple[float, float]] = []
        if rec["audio_type"] != "music":
            final, unclear = self._mark_unintelligible(ctx, path, final, dur)
        lang_final = forced or (max(lang_votes, key=lang_votes.get) if lang_votes else language)
        ctx.tools.call("db_save_segments", recording_id=ctx.rec_id, segments=final)
        unc = sum(1 for s in final if s.get("uncertain"))
        db.update_recording(ctx.rec_id, options={**(ctx.rec.get("options") or {}), "transcribed": True}, language=lang_final, language_confidence=(0.95 if forced else (max(lang_votes.values()) / max(sum(lang_votes.values()), 1)) if lang_votes else None),
                            status_detail=f"Transcribed {len(final)} segments")
        db.delete_artifacts(ctx.rec_id, ["translation_meta"])
        if gaps:
            ctx.warn(f"{len(gaps)} part(s) of the audio could not be transcribed ({', '.join(fmt_ts(a) + '–' + fmt_ts(b) for a, b in gaps[:4])}); marked as gaps in the transcript.")
        if unclear:
            ctx.warn(f"{len(unclear)} stretch(es) contain audible sound but no recognisable speech ({', '.join(fmt_ts(a) + '–' + fmt_ts(b) for a, b in unclear[:4])}); marked [unintelligible audio] instead of guessing.")
        if unc:
            ctx.warn(f"{unc} segment(s) have low recognition confidence and are marked [unclear].")
        words = sum(len(s['text'].split()) for s in final)
        return {"summary": f"{len(final)} segments · {words} words · {len(chunks)} chunk(s) · language {lang_name(lang_final)}" + (f" · {len(gaps)} gap(s)" if gaps else ""),
                "segments": len(final), "language": lang_final, "chunks": len(chunks), "gaps": gaps, "uncertain": unc}

    def _transcribe_chunk(self, ctx: Ctx, ch: dict, source: str, language: str | None, prompt: str | None, gaps: list, depth: int) -> tuple[list[dict], str | None]:
        try:
            res = ctx.tools.call("speech_to_text", path=ch["path"], language=language, prompt=prompt, hint={"source": source, "offset": ch["start"]})
        except ToolError as e:
            dur = ch["end"] - ch["start"]
            if depth < 2 and dur > 40 and ("provider rejected" not in str(e).lower()):
                # adaptation: split the failing chunk in two and retry each half independently
                mid = ch["start"] + dur / 2
                ctx.log("adapt", f"Chunk {fmt_ts(ch['start'])}–{fmt_ts(ch['end'])} failed ({str(e)[:80]}); splitting it into two halves and retrying", level="warn")
                out: list[dict] = []
                lang_c = None
                for k, (a, b) in enumerate(((ch["start"], mid), (mid, ch["end"]))):
                    f = str(Path(ch["path"]).with_name(Path(ch["path"]).stem + f"_s{depth}{k}.mp3"))
                    try:
                        real = ctx.tools.call("audio_extract", path=source, start=a, end=b, out=f)["path"]
                    except ToolError:
                        gaps.append((a, b))
                        continue
                    try:
                        s, l_ = self._transcribe_chunk(ctx, {"path": real, "start": a, "end": b, "index": ch["index"]}, source, language, prompt, gaps, depth + 1)
                        out += s
                        lang_c = lang_c or l_
                    finally:
                        Path(real).unlink(missing_ok=True)
                return out, lang_c
            ctx.log("adapt", f"Chunk {fmt_ts(ch['start'])}–{fmt_ts(ch['end'])} could not be transcribed; recording a gap and continuing", level="warn")
            gaps.append((ch["start"], ch["end"]))
            return [{"start": ch["start"], "end": ch["end"], "text": "[transcription unavailable for this part]", "uncertain": True, "kind": "gap", "confidence": 0.0}], None
        off = ch["start"]
        segs = []
        for s in res["segments"]:
            txt = (s.get("text") or "").strip()
            if not txt:
                continue
            nsp, lp, cr = s.get("no_speech_prob"), s.get("avg_logprob"), s.get("compression_ratio")
            if nsp is not None and nsp > 0.85 and (lp is None or lp < -0.8):
                continue  # hallucination on silence/noise
            unc = bool((lp is not None and lp < -1.0) or (nsp is not None and nsp > 0.55) or (cr is not None and cr > 2.4))
            segs.append({"start": off + s["start"], "end": off + s["end"], "text": txt, "uncertain": unc,
                         "confidence": round(float(math.exp(lp)), 3) if lp is not None else None, "kind": "speech"})
        return segs, norm_lang(res.get("language"))

    def _postprocess(self, segs: list[dict], music: bool) -> list[dict]:
        segs = sorted(segs, key=lambda s: (s["start"], s["end"]))
        out: list[dict] = []
        for s in segs:
            if out and s["text"].strip().lower() == out[-1]["text"].strip().lower() and s.get("kind") != "gap" and not music and out[-1].get("_rep", 0) >= 2:
                continue  # repeated hallucination loops
            if out and s["text"].strip().lower() == out[-1]["text"].strip().lower():
                s["_rep"] = out[-1].get("_rep", 0) + 1
            out.append(s)
        # sentence-level timestamps: split long segments at sentence boundaries (times interpolated by character count)
        final: list[dict] = []
        for s in out:
            s.pop("_rep", None)
            dur, text = s["end"] - s["start"], s["text"]
            parts = [p.strip() for p in re.split(r"(?<=[.!?。！？؟])\s+", text) if p.strip()]
            if s.get("kind") == "gap" or len(parts) < 2 or (dur < 9 and len(text) < 260):
                final.append(s)
                continue
            total, t = sum(len(p) for p in parts), s["start"]
            for p in parts:
                d = dur * len(p) / total
                final.append({**s, "start": round(t, 2), "end": round(t + d, 2), "text": p})
                t += d
        for i, s in enumerate(final):
            s["start"], s["end"] = round(s["start"], 2), round(max(s["end"], s["start"]), 2)
            if i and s["start"] < final[i - 1]["end"] - 0.001:
                final[i - 1]["end"] = max(final[i - 1]["start"], s["start"])
        return final

    def _mark_unintelligible(self, ctx: Ctx, path: str, segs: list[dict], dur: float) -> tuple[list[dict], list[tuple[float, float]]]:
        """Long stretches that have sound but no recognised words are flagged explicitly (never filled with invented text)."""
        import numpy as np
        out, marks, prev = [], [], 0.0
        for s in segs + [{"start": dur, "end": dur, "text": "", "_end": True}]:
            gap = s["start"] - prev
            if gap > 5.0:
                try:
                    from ..tools import audio as A
                    pcm = A.decode_pcm(path, 16000, start=prev + 0.5, dur=min(gap - 1.0, 90))
                    x = pcm.astype(np.float32) / 32768.0
                    db_ = 20 * np.log10(np.sqrt((x ** 2).mean()) + 1e-9) if len(x) else -99
                except Exception:  # noqa: BLE001
                    db_ = -99
                if db_ > -40:
                    out.append({"start": round(prev, 2), "end": round(s["start"], 2), "text": "[unintelligible audio]", "uncertain": True, "kind": "gap", "confidence": 0.0})
                    marks.append((prev, s["start"]))
            if not s.get("_end"):
                out.append(s)
                prev = max(prev, s["end"])
        if marks:
            ctx.log("decision", f"{len(marks)} stretch(es) have audible sound but no recognised speech → marked as unintelligible", level="warn")
        return out, marks

    # ------------------------------------------------------------------ speakers
    def diarize(self, ctx: Ctx) -> dict:
        rec = ctx.rec
        if rec["audio_type"] == "music":
            return {"summary": "Skipped: speaker separation does not apply to music"}
        segs = ctx.segments()
        if len(segs) < 6:
            return {"summary": "Too few segments to separate speakers"}
        try:
            res = ctx.tools.call("speaker_cluster", path=rec["stored_path"], segments=[{"start": s["start"], "end": s["end"], "kind": s.get("kind")} for s in segs])
        except ToolError as e:
            ctx.warn(f"Speaker separation unavailable: {e}")
            return {"summary": "Speaker separation unavailable"}
        names = (rec.get("speakers") or {})
        if res["n"] > 1:
            db.update_segment_speakers(ctx.rec_id, {i: names.get(l, l) for i, l in res["labels"].items()})
        opts = {**(rec.get("options") or {}), "speaker_method": res["note"], "speaker_count": res["n"], "speaker_confidence": round(res["confidence"], 2)}
        db.update_recording(ctx.rec_id, options=opts)
        return {"summary": (f"{res['n']} speakers separated (silhouette {res['confidence']:.2f}; experimental)" if res["n"] > 1 else "Single speaker (no clearly separable voices)")}

    # ------------------------------------------------------------------ music path
    def music(self, ctx: Ctx) -> dict:
        from ..llm import get_llm  # noqa: F401
        rec = ctx.rec
        segs = ctx.segments()
        spans = [[s["start"], s["end"]] for s in segs if s.get("kind") != "gap"]
        feats = ctx.tools.call("music_features", path=rec["stored_path"], lyric_spans=spans or None)
        ctx.progress(0.5)
        lyrics = [{"idx": s["idx"], "start": s["start"], "end": s["end"], "text": s["text"]} for s in segs if s.get("kind") != "gap"]
        has_vocals = bool(lyrics)
        payload = {"features": {k: v for k, v in feats.items() if k not in ("energy_curve",)}, "lyrics": lyrics, "has_vocals": has_vocals, "lang": rec.get("language")}
        sys_p = ("You are the music-analysis step of AudioMind. You get *measured* audio features (tempo, key estimate, energy, timbre cues, a self-similarity based segmentation with repeated-section "
                 "clusters A/B/C...) and, if available, timestamped lyrics. Label each structural section as one of: Intro, Verse, Pre-Chorus, Chorus, Bridge, Instrumental, Outro (use cluster repetition, "
                 "energy and vocal_ratio as evidence; repeated high-energy vocal sections are usually the chorus). Describe mood and broad musical characteristics ONLY from the measured values. "
                 "Instrument identification from audio is unreliable: give at most hedged 'timbral cues'. If lyrics exist, give a literal translation-free summary of what the words say and, separately, an interpretation of the meaning, "
                 "clearly marked as interpretation. Return JSON: {\"labels\":[{\"i\":<section index>,\"label\":str,\"description\":str}],\"mood\":{\"summary\":str,\"tags\":[str]},\"characteristics\":[str],"
                 "\"instrument_cues\":[str],\"meaning\":{\"literal_summary\":str,\"interpretation\":str,\"themes\":[str]}|null,\"limitations\":[str]}")
        user = "MEASURED FEATURES:\n" + str({k: v for k, v in payload["features"].items() if k != "structure"}) + "\nSECTIONS:\n" + "\n".join(
            f"{i}: {s['start']:.0f}-{s['end']:.0f}s cluster {s['cluster']} energy {s['energy']} vocal_ratio {s['vocal_ratio']}" for i, s in enumerate(feats["structure"])) + (
            "\nLYRICS:\n" + "\n".join(f"[{fmt_ts(l['start'])}] {l['text']}" for l in lyrics) if lyrics else "\nNo lyrics were recognised.")
        try:
            res = ctx.llm.json("music_describe", sys_p, user, payload=payload, max_tokens=2500)
        except ProviderUnavailable:
            res = {}
        labels = {int(x["i"]): x for x in res.get("labels", []) if isinstance(x, dict) and "i" in x}
        allowed = {"Intro", "Verse", "Pre-Chorus", "Chorus", "Bridge", "Instrumental", "Outro"}
        structure = []
        for i, s in enumerate(feats["structure"]):
            lab = labels.get(i, {})
            structure.append({**s, "label": lab.get("label") if lab.get("label") in allowed else "Section", "description": lab.get("description", "")})
        lyric_segments = [{"idx": l["idx"], "start": l["start"], "end": l["end"], "text": l["text"]} for l in lyrics]
        art = {"features": {k: v for k, v in feats.items() if k not in ("structure", "energy_curve")}, "energy_curve": feats["energy_curve"], "structure": structure,
               "mood": res.get("mood") or {"summary": "", "tags": []}, "characteristics": res.get("characteristics", []), "instrument_cues": res.get("instrument_cues", []),
               "has_vocals": has_vocals, "lyrics_status": "extracted" if has_vocals else "none", "lyrics": lyric_segments, "meaning": res.get("meaning"),
               "limitations": res.get("limitations") or ["Tempo, key and structure are signal-processing estimates; instrument identification is not performed.",
                                                          "Lyrics come from a speech-recognition model and may contain errors on sung vocals."], "language": rec.get("language") or "en"}
        ctx.tools.call("db_save_artifact", recording_id=ctx.rec_id, kind="music", data=art, lang=rec.get("language") or "", variant="")
        return {"summary": f"{feats['tempo_bpm']:.0f} BPM · {feats['key']} · {len(structure)} sections" + (" · lyrics extracted" if has_vocals else " · instrumental"), "artifact": "music"}
