"""Unit tests for recipe.toml defaults, CLI overrides, validation, and launchd plist rendering."""

from __future__ import annotations

import plistlib
import unittest

from mac import config, launchd


class RecipeConfigTests(unittest.TestCase):
    def test_defaults_validate_and_enable_q8_backbone_dflash2_vision(self) -> None:
        s = config.load(environ={})
        self.assertEqual(config.validate(s), [])
        args = s.serve_args()
        env = s.serve_env()
        self.assertEqual(env.get("TF_QWEN4_Q8_BACKBONE"), "1")
        self.assertIn("--vision", args)
        self.assertIn("--vision-urls", args)
        self.assertIn("--drafter", args)
        self.assertIn("--instruct-sampling", args)
        self.assertEqual(args[args.index("--context") + 1], "1048576")

    def test_mtp_drafter_omits_external_drafter_flag(self) -> None:
        s = config.load(environ={"DRAFTER": "mtp"})
        self.assertEqual(config.validate(s), [])
        args = s.serve_args()
        self.assertNotIn("--drafter", args)
        self.assertNotIn("--no-drafts", args)

    def test_reference_profile_disables_drafts(self) -> None:
        s = config.load(environ={"PROFILE": "reference"})
        self.assertEqual(config.validate(s), [])
        args = s.serve_args()
        self.assertIn("--no-drafts", args)
        self.assertNotIn("--drafter", args)

    def test_blackfrost_preset_resolves_cyber_drafter(self) -> None:
        s = config.load(environ={"DRAFTER": "blackfrost"})
        self.assertEqual(config.validate(s), [])
        self.assertEqual(s.effective_drafter_repo, "Blackfrost-AI/Cyber-Frost-35B-DFlash2")

    def test_launchd_renders_valid_plist(self) -> None:
        s = config.load(environ={})
        xml = launchd.render(s, host="0.0.0.0", port=8888)
        data = plistlib.loads(xml.encode("utf-8"))
        self.assertEqual(data["Label"], launchd.LABEL)
        self.assertEqual(data["EnvironmentVariables"]["TF_QWEN4_Q8_BACKBONE"], "1")


if __name__ == "__main__":
    unittest.main()
