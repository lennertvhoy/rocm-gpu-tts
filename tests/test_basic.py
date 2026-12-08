"""Unit tests for rocm-gpu-tts (pure Python; no GPU or model weights required).

Run: python3 -m unittest discover -s tests -v
"""
import io
import os
import sys
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from gpu_tts import cli, client, config, guard, speechml as S
from gpu_tts.clean import clean_markdown
from gpu_tts.lang import detect
from gpu_tts.normalize import normalize


class Normalize(unittest.TestCase):
    def test_nl_numbers(self):
        self.assertEqual(normalize("12,5 %", "nl"), "twaalf komma vijf procent")
        self.assertIn("zeventien komma achttien gigabyte", normalize("17,18 GB", "nl"))
        self.assertEqual(normalize("1.048.576", "nl"), "een miljoen achtenveertigduizendvijfhonderdzesenzeventig")
        self.assertIn("in negentienhonderd zevenentwintig", normalize("in 1927", "nl"))
        self.assertIn("tien tot de macht vijfentwintig", normalize("10^25", "nl"))
        self.assertIn("zeventien oktober tweeduizend zesentwintig", normalize("17-10-2026", "nl"))
        self.assertIn("veertien uur dertig", normalize("14:30", "nl"))

    def test_en_numbers(self):
        self.assertEqual(normalize("12.5%", "en"), "twelve point five percent")
        self.assertIn("forty-two tests", normalize("42 tests", "en"))
        self.assertIn("seventeen point one eight gigabytes", normalize("17.18 GB", "en"))
        self.assertIn("twenty nineteen", normalize("since 2019", "en"))

    def test_keeps_words_with_digits(self):
        self.assertIn("mp3", normalize("mp3 en GPT-5", "nl"))
        self.assertEqual(normalize("1.2.3", "en"), "1.2.3")

    def test_whitespace_preserved(self):
        self.assertEqual(normalize(" a 5 ", "en"), " a five ")


class Clean(unittest.TestCase):
    def test_markdown(self):
        t = clean_markdown("# Titel\n\n- punt **een**\n\n```py\nprint(1)\n```\nZie https://example.org/a en `code`.", "nl")
        self.assertNotIn("print", t)
        self.assertNotIn("http", t)
        self.assertNotIn("*", t)
        self.assertNotIn("`", t)
        self.assertIn("link", t)


class Lang(unittest.TestCase):
    def test_pause_marker_keeps_punctuation_before_it(self):
        out = clean_markdown("Is dit de vraag? [pause 600ms]\nEen zin zonder punt [pauze 2]\n[hoofdstuk Blok 1]\nVolgende", "nl")
        self.assertEqual(out, "Is dit de vraag? [pause 600ms]\nEen zin zonder punt. [pauze 2]\n[hoofdstuk Blok 1]\nVolgende.")

    def test_detect(self):
        self.assertEqual(detect("Dit is een test van de taal en het werkt goed"), "nl")
        self.assertEqual(detect("The build finished and all tests passed"), "en")
        self.assertEqual(detect("12345"), "en")


class Markup(unittest.TestCase):
    def test_ssml_features(self):
        items = S.parse('<speak lang="nl">Een <sub alias="kjoebit">qubit</sub> is <say-as interpret-as="characters">AI</say-as>.'
                        '<break time="800ms"/><mark name="K1"/><prosody style="(whispering)" volume="soft">Stil.</prosody>'
                        '<lang xml:lang="en">Hello 42.</lang></speak>')
        kinds = [type(i).__name__ for i in items]
        self.assertEqual(kinds, ["Say", "Pause", "Mark", "Say", "Say"])
        self.assertEqual(items[0].text, "Een kjoebit is A-I.")
        self.assertAlmostEqual(items[1].seconds, 0.8)
        self.assertEqual(items[3].style, "whispering")
        self.assertLess(items[3].volume_db, 0)
        self.assertEqual((items[4].lang, items[4].text), ("en", "Hello forty-two."))

    def test_shorthands(self):
        items = S.parse("# comment\nEen zin. [pauze 2] Nog een. [hoofdstuk Blok 1] Slot.", comments=True)
        self.assertEqual([type(i).__name__ for i in items], ["Say", "Pause", "Say", "Mark", "Say"])
        self.assertEqual(items[1].seconds, 2.0)
        self.assertEqual(items[3].name, "Blok 1")

    def test_plain_with_angle_brackets(self):
        items = S.parse("a < b en b > a", default_lang="nl")
        self.assertEqual(len(items), 1)

    def test_chunking(self):
        c = S.chunk("Eerste zin. Tweede zin is veel langer, en bevat komma's; en nog veel meer tekst om te splitsen. " * 3, max_chars=100)
        self.assertTrue(all(len(v) <= 130 for k, v in c if k == "text"))


class GuardTests(unittest.TestCase):
    def test_manual_hold_blocks(self):
        with tempfile.TemporaryDirectory() as td:
            cfg_dir = Path(td)
            (cfg_dir / "disabled").write_text("maintenance\n")
            with mock.patch.object(config, "CONFIG_DIR", cfg_dir):
                ok, why = guard.check(cfg=config.DEFAULTS, starting=True, use_cache=False)
            self.assertFalse(ok)
            self.assertIn("manual hold", why)
            self.assertIn("maintenance", why)

    def test_busy_hook_json_and_exit_code(self):
        with tempfile.TemporaryDirectory() as td:
            cfg_dir = Path(td)
            cfg = {"guard": {"busy_command": "fake-hook status", "min_available_gib": 0.1, "min_free_vram_gib": 0.1}}
            with mock.patch.object(config, "CONFIG_DIR", cfg_dir), \
                 mock.patch("shutil.which", return_value="/usr/bin/fake-hook"), \
                 mock.patch("gpu_tts.guard.mem_available_gib", return_value=32.0), \
                 mock.patch("gpu_tts.guard.vram_free_gib", return_value=14.0):
                with mock.patch("subprocess.run", return_value=mock.Mock(returncode=0, stdout='{"busy": true}')):
                    ok, why = guard.check(cfg=cfg, starting=True, use_cache=False)
                    self.assertFalse(ok)
                    self.assertIn("busy hook", why)

                with mock.patch("subprocess.run", return_value=mock.Mock(returncode=0, stdout='{"busy": false}')):
                    ok, why = guard.check(cfg=cfg, starting=True, use_cache=False)
                    self.assertTrue(ok)
                    self.assertEqual(why, "ok")

                with mock.patch("subprocess.run", return_value=mock.Mock(returncode=1, stdout="")):
                    ok, _ = guard.check(cfg=cfg, starting=True, use_cache=False)
                    self.assertFalse(ok)


class OffTmpAndFastFail(unittest.TestCase):
    def test_cache_dirs_outside_tmp(self):
        for attr in ("CACHE_DIR", "TMP_DIR", "TORCHINDUCTOR_DIR", "TRITON_DIR"):
            self.assertTrue(hasattr(config, attr), f"config.{attr} missing")
            p = getattr(config, attr)
            self.assertTrue(str(p).startswith(str(config.CACHE_DIR)), f"{attr}={p}")
            self.assertFalse(str(p).startswith("/tmp/"), f"{attr} must not be under /tmp")

    def test_systemd_unit_template_sets_off_tmp_cache_env(self):
        unit = REPO_ROOT / "systemd" / "rocm-gpu-tts.service"
        self.assertTrue(unit.is_file(), "systemd unit template missing")
        txt = unit.read_text(encoding="utf-8")
        for key in ("Environment=TMPDIR=", "Environment=TORCHINDUCTOR_CACHE_DIR=", "Environment=TRITON_CACHE_DIR="):
            self.assertIn(key, txt)
        self.assertIn("rocm-gpu-tts/cache/", txt)

    def test_systemd_unit_failure_detects_failed_and_ignores_active(self):
        def fake_active(cmd, **kw):
            return mock.Mock(returncode=0, stdout="ActiveState=active\nSubState=running\nResult=success\nExecMainStatus=0\n")

        with mock.patch("subprocess.run", side_effect=fake_active):
            self.assertIsNone(client.systemd_unit_failure())

        def fake_failed(cmd, **kw):
            if cmd[0] == "systemctl":
                return mock.Mock(returncode=0, stdout="ActiveState=failed\nSubState=failed\nResult=exit-code\nExecMainStatus=1\n")
            return mock.Mock(returncode=0, stdout="Running on device: cuda\nLLVM ERROR: IO failure on output stream: Disk quota exceeded\n")

        with mock.patch("subprocess.run", side_effect=fake_failed):
            msg = client.systemd_unit_failure()
            self.assertIsNotNone(msg)
            self.assertIn("exit-code", msg)
            self.assertIn("LLVM ERROR", msg)

        def fake_inactive(cmd, **kw):
            return mock.Mock(returncode=0, stdout="ActiveState=inactive\nSubState=dead\nResult=success\nExecMainStatus=0\n")

        with mock.patch("subprocess.run", side_effect=fake_inactive):
            self.assertIsNone(client.systemd_unit_failure(allow_inactive=False))
            msg = client.systemd_unit_failure(allow_inactive=True)
            self.assertIsNotNone(msg)
            self.assertIn("exited", msg)

    def test_cmd_render_fails_fast_on_unit_failure(self):
        ticks = iter([0.0, 0.5, 3.0, 6.0, 9.0, 500.0])
        sleeps = []
        buf = io.StringIO()
        with tempfile.TemporaryDirectory() as td:
            out_mp3 = Path(td) / "out.mp3"
            args = Namespace(input="Hello world.", output=str(out_mp3), lang="en", voice="en-male",
                             steps=None, title="Test", bitrate="96k", no_loudnorm=False,
                             no_normalise=False, keep_comments=False)
            with mock.patch.object(client, "daemon_state", return_value=None), \
                 mock.patch("gpu_tts.guard.check", return_value=(True, "ok")), \
                 mock.patch.object(client, "ensure_started", return_value="systemd"), \
                 mock.patch.object(client, "systemd_unit_failure", return_value="failed (exit-code, status=1): LLVM ERROR: Disk quota exceeded"), \
                 mock.patch("gpu_tts.cli.time.time", side_effect=lambda: next(ticks, 500.0)), \
                 mock.patch("gpu_tts.cli.time.sleep", side_effect=lambda s: sleeps.append(s)), \
                 mock.patch("sys.stdout", buf):
                rc = cli.cmd_render(args)
        self.assertEqual(rc, 1)
        self.assertLessEqual(len(sleeps), 2, f"waited too long: {len(sleeps)} sleeps")
        self.assertIn("LLVM ERROR", buf.getvalue())

    def test_cmd_render_uses_off_tmp_dir_and_cleans_up_on_error(self):
        seen_req = {}

        def fake_stream(req, **kw):
            seen_req.update(req)
            yield "event", {"event": "error", "message": "boom"}

        with tempfile.TemporaryDirectory() as td:
            custom_tmp = Path(td) / "cache-tmp"
            out_mp3 = Path(td) / "out.mp3"
            args = Namespace(input="Hello world.", output=str(out_mp3), lang="en", voice="en-male",
                             steps=None, title="Test", bitrate="96k", no_loudnorm=False,
                             no_normalise=False, keep_comments=False)
            with mock.patch.object(config, "TMP_DIR", custom_tmp, create=True), \
                 mock.patch.object(client, "daemon_state", return_value={"pid": 123}), \
                 mock.patch.object(client, "stream", side_effect=fake_stream), \
                 mock.patch("sys.stdout", io.StringIO()):
                rc = cli.cmd_render(args)
            self.assertEqual(rc, 1)
            self.assertIn("out", seen_req)
            self.assertTrue(str(seen_req["out"]).startswith(str(custom_tmp)), f"render wav went to {seen_req['out']}")
            self.assertEqual(list(custom_tmp.glob("tts-render-*")), [], "temp render dir leaked on error")


if __name__ == "__main__":
    unittest.main()
