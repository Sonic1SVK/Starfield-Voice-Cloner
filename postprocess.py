"""Optional Windows-only post-step: finalized 32 kHz mono WAVs -> .wem (PC/Xbox/PS5) and .ffxanim (parallel ffxc)."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from xml.sax.saxutils import quoteattr

from common import BASE

MSG = {
    "en": dict(start="Post-processing {n} lines [{plat}]", none="No finalized WAVs, nothing to do",
               lips="Generating lip-sync ({m})", wem="Converting to .wem ({plat})", missing="Not found: {p}",
               code="{t} exited with code {c}, see {log}", timeout="{t} timed out",
               fallback="CreationKit made no .ffxanim for {n} lines, trying LipGenerator + ffxc",
               noplugin="Plugin {p} is not in {d}, skipping -GenerateLips", ver="Wwise 2021.1 is recommended, found {p}",
               newproj="CK Wwise project not found, creating a minimal one",
               done="{k}: {a}/{n} files in {d}", fail="Failed: {e}"),
    "sk": dict(start="Dodatočné spracovanie {n} replík [{plat}]", none="Žiadne finálne WAV, niet čo robiť",
               lips="Generujem lip-sync ({m})", wem="Konvertujem do .wem ({plat})", missing="Nenájdené: {p}",
               code="{t} skončil s kódom {c}, pozri {log}", timeout="{t} prekročil časový limit",
               fallback="CreationKit nevytvoril .ffxanim pre {n} replík, skúšam LipGenerator + ffxc",
               noplugin="Plugin {p} nie je v {d}, preskakujem -GenerateLips", ver="Odporúčaný je Wwise 2021.1, nájdený {p}",
               newproj="CK Wwise projekt sa nenašiel, vytváram minimálny",
               done="{k}: {a}/{n} súborov v {d}", fail="Zlyhalo: {e}"),
}


class Post:
    def __init__(self, cfg, lang):
        self.cfg, self.t = cfg, MSG.get(lang, MSG["en"])
        self.cache = BASE / "cache" / "post"
        self.log = self.cache / "post.log"

    def say(self, key, warn=False, **kw):
        print(f"[POST] {'WARNING: ' if warn else ''}{self.t[key].format(**kw)}", flush=True)

    def need(self, path):
        ok = bool(path) and Path(path).is_file()
        if not ok:
            self.say("missing", True, p=path or "?")
        return ok

    def run(self, args, cwd, timeout):
        tool = Path(args[0]).name
        with open(self.log, "ab") as out:
            out.write(f"\n> {subprocess.list2cmdline([str(a) for a in args])}\n".encode())
            out.flush()
            try:
                code = subprocess.run([str(a) for a in args], cwd=cwd, stdout=out, stderr=subprocess.STDOUT,
                                      stdin=subprocess.DEVNULL, timeout=timeout,
                                      creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).returncode
            except subprocess.TimeoutExpired:
                self.say("timeout", True, t=tool)
                return False
        if code:
            self.say("code", True, t=tool, c=code, log=self.log)
        return code == 0

    def lips_ck(self, wavs, rel, plugin, tmp):
        ck = Path(self.cfg["ck"])
        data = ck.parent / "Data"
        if not (data / plugin).is_file():
            self.say("noplugin", True, p=plugin, d=data)
            return {}
        stage = data / rel
        stage.mkdir(parents=True, exist_ok=True)
        added, start = [], time.time() - 2
        try:
            for name, wav in wavs.items():
                dst = stage / f"{name}.wav"
                if dst.resolve() != wav.resolve():
                    if not dst.exists():
                        added.append(dst)
                    shutil.copy2(wav, dst)
            self.run([ck, f"-GenerateLips:{plugin}"], ck.parent, 600 + 5 * len(wavs))
            made = {}
            for name in wavs:
                f = stage / f"{name}.ffxanim"
                if f.is_file() and f.stat().st_mtime >= start:
                    made[name] = Path(shutil.copy2(f, tmp / f.name))
            return made
        finally:
            for f in added:
                f.unlink(missing_ok=True)

    def lips_tools(self, wavs, texts, voice_type, tmp):
        tools = Path(self.cfg["ck"]).parent / "Tools"
        sex = self.cfg.get("face", "auto")
        if sex == "auto":
            v = voice_type.lower()
            sex = "male" if v.startswith("npcm") or ("male" in v and "female" not in v) else "female"
        face = tools / "FaceFX" / f"StarfieldHuman{sex.title()}.facefx"
        gen, ffxc = tools / "LipGenerator" / "LipGenerator.exe", tools / "FaceFX" / "ffxc.exe"
        genesis = tools / "FaceFX" / "GenesisDefault.facefx"
        if not all([self.need(p) for p in (gen, ffxc, face, genesis)]):
            return {}
        shutil.copy2(face, tmp / face.name)
        sets = []
        for i, (name, wav) in enumerate(wavs.items(), 1):
            shutil.copy2(wav, tmp / f"{name}.wav")
            text = texts[name].replace('"', "'")
            self.run([gen, f"{name}.wav", text, face, genesis, f"-OutputFileName:{name}.animset"], tmp, 120)
            if (tmp / f"{name}.animset").is_file():
                sets.append(name)
            if i % 50 == 0 or i == len(wavs):
                print(f"[POST] LipGenerator {i}/{len(wavs)}", flush=True)
        if not sets:
            return {}

        workers = min(max(os.cpu_count() or 4, 1), 8, len(sets))
        chunks = [sets[i::workers] for i in range(workers)]
        out_root = tmp / "out"
        out_root.mkdir(parents=True, exist_ok=True)

        def compile_chunk(idx, chunk):
            proj = tmp / f"batch_{idx}.ffxcproj"
            chunk_out = out_root / f"c_{idx}"
            chunk_out.mkdir(parents=True, exist_ok=True)
            proj.write_text(
                f"version: 1\nitems:\n  - facefx_file: {face.name}\n    mount_files:\n"
                + "".join(f"      - {n}.animset\n" for n in chunk),
                encoding="utf-8",
            )
            self.run([ffxc, "--nologo", "-p=x86", f"-o={chunk_out}", proj], tmp, 1800)
            return len(chunk)

        done_cnt = 0
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(compile_chunk, idx, ch) for idx, ch in enumerate(chunks) if ch]
            for fut in as_completed(futs):
                done_cnt += fut.result()
                print(f"[POST] ffxc {done_cnt}/{len(sets)} ({workers} CPU threads)", flush=True)

        return {f.stem: f for f in out_root.rglob("*.ffxanim")}

    def lips(self, wavs, texts, rel, plugin, voice_type, tmp):
        if not self.need(self.cfg.get("ck")):
            return {}
        method, made = self.cfg.get("method", "tools"), {}
        if method != "tools" and plugin.lower() != "starfield.esm":
            self.say("lips", m="CreationKit -GenerateLips")
            made = self.lips_ck(wavs, rel, plugin, tmp)
        left = {n: w for n, w in wavs.items() if n not in made}
        if left and method != "ck":
            if method == "auto":
                self.say("fallback", True, n=len(left))
            self.say("lips", m="LipGenerator + ffxc")
            made.update(self.lips_tools(left, texts, voice_type, tmp))
        return made

    def wwise_project(self, wwise, platform):
        src = Path(self.cfg.get("ck") or "").parent / "Tools" / "wwise" / "Starfield"
        if (src / "Starfield.wproj").is_file():
            copy = self.cache / "wwise_ck"
            if not (copy / "Starfield.wproj").is_file():
                shutil.copytree(src, copy, dirs_exist_ok=True)
            return copy / "Starfield.wproj", "Voice Conversion"
        self.say("newproj", True)
        wproj = self.cache / "wwise_min" / "Voice" / "Voice.wproj"
        if not wproj.is_file():
            self.run([wwise, "create-new-project", wproj, "--platform", platform], self.cache, 300)
        return wproj, "Vorbis Quality High"

    def wem(self, wavs, tmp):
        wwise = self.cfg.get("wwise")
        if not self.need(wwise):
            return {}
        if "2021.1" not in wwise:
            self.say("ver", True, p=wwise)
        platform = self.cfg.get("platform", "Windows")
        wproj, conversion = self.wwise_project(wwise, platform)
        if not self.need(wproj):
            return {}
        src = tmp / "batch.wsources"
        root = next(iter(wavs.values())).parent.resolve()
        src.write_text('<?xml version="1.0" encoding="UTF-8"?>\n'
                       f'<ExternalSourcesList SchemaVersion="1" Root={quoteattr(str(root))}>\n'
                       + "".join(f'  <Source Path={quoteattr(w.name)} Conversion={quoteattr(conversion)} '
                                 f'Destination={quoteattr(n + ".wem")}/>\n' for n, w in wavs.items())
                       + "</ExternalSourcesList>\n", encoding="utf-8")
        self.say("wem", plat=platform)
        self.run([wwise, "convert-external-source", wproj, "--platform", platform,
                  "--source-file", src, "--output", tmp / "wem"], tmp, 3600)
        return {f.stem: f for f in (tmp / "wem").rglob("*.wem")}


def run(manifest, final_dir, cfg, lang="en"):
    if sys.platform != "win32" or not (cfg.get("wem") or cfg.get("lips")):
        return
    post = Post(cfg, lang)
    try:
        texts = {n: ln["text"] for n, ln in manifest["lines"].items()}
        final_dir = Path(final_dir)
        wavs = {n: final_dir / f"{n}.wav" for n in texts if (final_dir / f"{n}.wav").is_file()}
        if not wavs:
            return post.say("none")
        plugin, vt = manifest["plugin"], manifest["voice_type"]
        platform = cfg.get("platform", "Windows")
        rel = Path("Sound") / "Voice" / final_dir.parent.name / final_dir.name
        dest_root = Path(cfg["data_dir"]) if cfg.get("data_dir") else (BASE / "output")
        dest = dest_root / rel
        tmp = post.cache / "tmp"
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        dest.mkdir(parents=True, exist_ok=True)
        post.say("start", n=len(wavs), plat=platform)
        results = {}
        for kind, ext in (("lips", ".ffxanim"), ("wem", ".wem")):
            if not cfg.get(kind):
                continue
            try:
                made = post.lips(wavs, texts, rel, plugin, vt, tmp) if kind == "lips" else post.wem(wavs, tmp)
                for name in wavs:
                    (dest / f"{name}{ext}").unlink(missing_ok=True)
                    if name in made:
                        shutil.copy2(made[name], dest / f"{name}{ext}")
                        if dest.resolve() != final_dir.resolve():
                            shutil.copy2(made[name], final_dir / f"{name}{ext}")
                results[kind] = set(made) & set(wavs)
                post.say("done", k=ext, a=len(results[kind]), n=len(wavs), d=dest)
            except Exception as e:
                results[kind] = set()
                post.say("fail", True, e=e)
        if not cfg.get("keep_wav", True) and results:
            for name in set.intersection(*results.values()):
                wavs[name].unlink(missing_ok=True)
    except Exception as e:
        post.say("fail", True, e=e)
def run_live_lips(manifest, out_dir, final_dir, cfg, lang="en"):
    if sys.platform != "win32" or not cfg.get("lips"):
        return 0
    post = Post(cfg, lang)
    if not post.need(cfg.get("ck")):
        return 0
    out_dir, final_dir = Path(out_dir), Path(final_dir)
    final_dir.mkdir(parents=True, exist_ok=True)
    rel = Path("Sound") / "Voice" / final_dir.parent.name / final_dir.name
    dest_root = Path(cfg["data_dir"]) if cfg.get("data_dir") else (BASE / "output")
    dest = dest_root / rel
    dest.mkdir(parents=True, exist_ok=True)

    texts = {n: ln["text"] for n, ln in manifest.get("lines", {}).items()}
    pending = {}
    for n in texts:
        if (final_dir / f"{n}.ffxanim").is_file() or (dest / f"{n}.ffxanim").is_file():
            continue
        for cand in (final_dir / f"{n}.wav", out_dir / f"{n}.wav"):
            if cand.is_file() and cand.stat().st_size > 44:
                pending[n] = cand
                break
    if not pending:
        return 0

    tmp = post.cache / "live_tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True, exist_ok=True)
    post.cache.mkdir(parents=True, exist_ok=True)

    prepared = {}
    try:
        import soundfile as sf
        import numpy as np
        for n, src in pending.items():
            data, sr = sf.read(str(src), dtype="float32", always_2d=False)
            if getattr(data, "ndim", 1) > 1:
                data = data.mean(axis=1)
            if sr != 32000 and len(data) > 0:
                x_old = np.linspace(0.0, 1.0, num=len(data), endpoint=False)
                x_new = np.linspace(0.0, 1.0, num=max(1, int(round(len(data) * 32000.0 / sr))), endpoint=False)
                data = np.interp(x_new, x_old, data).astype(np.float32)
            dst_wav = tmp / f"{n}_32k.wav"
            sf.write(str(dst_wav), data, 32000, subtype="PCM_16")
            prepared[n] = dst_wav
    except Exception:
        prepared = dict(pending)

    made = post.lips(prepared, texts, rel, manifest["plugin"], manifest["voice_type"], tmp)
    count = 0
    for n, ffx in made.items():
        if Path(ffx).is_file():
            shutil.copy2(ffx, final_dir / f"{n}.ffxanim")
            if dest.resolve() != final_dir.resolve():
                shutil.copy2(ffx, dest / f"{n}.ffxanim")
            count += 1
    return count
