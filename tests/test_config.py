"""Unit tests for model name / directory resolution (no ComfyUI required).

Run from the plugin root:

    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from wevisone_comfy import config  # noqa: E402


def make_model_dir(root: Path, name: str, hidden_size: int) -> Path:
    path = Path(root) / name
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text(
        json.dumps({"text_config": {"hidden_size": hidden_size}}), encoding="utf-8"
    )
    (path / "mask_decoder.pt").write_bytes(b"stub")
    (path / "model.safetensors").write_bytes(b"stub")
    return path


class ModelNameTests(unittest.TestCase):
    def test_normalize_aliases(self):
        self.assertEqual(config.normalize_model_name("4b"), "WeVisOne-VL-4B")
        self.assertEqual(config.normalize_model_name("WeVisOne-VL-2B"), "WeVisOne-VL-2B")
        self.assertEqual(
            config.normalize_model_name("tencent/WeVisOne-VL-4B"), "WeVisOne-VL-4B"
        )
        self.assertEqual(config.normalize_model_name(""), "WeVisOne-VL-4B")
        self.assertEqual(config.normalize_model_name("weird"), "WeVisOne-VL-4B")

    def test_repo_ids(self):
        self.assertEqual(
            config.model_repo_id("WeVisOne-VL-4B"), "tencent/WeVisOne-VL-4B"
        )
        self.assertEqual(
            config.model_repo_id("2b"), "tencent/WeVisOne-VL-2B"
        )


class ModelDirTests(unittest.TestCase):
    def test_detect_by_hidden_size(self):
        with tempfile.TemporaryDirectory() as tmp:
            four = make_model_dir(Path(tmp), "anything", 2560)
            two = make_model_dir(Path(tmp), "whatever", 2048)
            self.assertEqual(config.detect_model_name(four), "WeVisOne-VL-4B")
            self.assertEqual(config.detect_model_name(two), "WeVisOne-VL-2B")

    def test_is_model_dir_requires_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = make_model_dir(Path(tmp), "WeVisOne-VL-4B", 2560)
            self.assertTrue(config.is_model_dir(path))
            (path / "model.safetensors").unlink()
            self.assertFalse(config.is_model_dir(path))

    def test_find_layout_with_model_subdir(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_model_dir(root, "WeVisOne-VL-4B", 2560)
            found = config.find_model_dir("WeVisOne-VL-4B", roots=[root])
            self.assertEqual(found, root / "WeVisOne-VL-4B")
            self.assertIsNone(config.find_model_dir("WeVisOne-VL-2B", roots=[root]))

    def test_find_layout_with_root_as_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = make_model_dir(Path(tmp), "custom-name", 2048)
            found = config.find_model_dir("WeVisOne-VL-2B", roots=[path])
            self.assertEqual(found, path)

    def test_rejects_mislabeled_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 4B weights in a folder that claims to be 2B
            make_model_dir(root, "WeVisOne-VL-2B", 2560)
            self.assertIsNone(config.find_model_dir("WeVisOne-VL-2B", roots=[root]))

    def test_explicit_path_wins(self):
        with tempfile.TemporaryDirectory() as tmp:
            four = make_model_dir(Path(tmp), "WeVisOne-VL-4B", 2560)
            found = config.find_model_dir("WeVisOne-VL-2B", explicit_path=str(four))
            self.assertEqual(found, four)

    def test_explicit_parent_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_model_dir(root, "WeVisOne-VL-4B", 2560)
            found = config.find_model_dir("WeVisOne-VL-4B", explicit_path=str(root))
            self.assertEqual(found, root / "WeVisOne-VL-4B")


if __name__ == "__main__":
    unittest.main()

class ModelHandleTests(unittest.TestCase):
    """ModelHandle resolves paths without loading torch / the checkpoint."""

    def test_handle_uses_selected_model(self):
        from unittest import mock

        from wevisone_comfy.runtime import ModelHandle

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            two = make_model_dir(root, "WeVisOne-VL-2B", 2048)
            with mock.patch.object(config, "model_roots", return_value=[root]):
                handle = ModelHandle(model_name="2b", auto_download=False)
            self.assertEqual(handle.model_name, "WeVisOne-VL-2B")
            self.assertEqual(Path(handle.resolved_path), two.resolve())

    def test_handle_downloads_when_missing(self):
        from unittest import mock

        from wevisone_comfy.runtime import ModelHandle

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            def fake_download(name, target):
                make_model_dir(Path(target).parent, Path(target).name, 2048)
                return Path(target)

            with mock.patch.object(config, "model_roots", return_value=[]), mock.patch.object(
                config, "download_root", return_value=root
            ), mock.patch.object(config, "download_model", side_effect=fake_download) as downloader:
                handle = ModelHandle(model_name="WeVisOne-VL-2B", auto_download=True)

            downloader.assert_called_once()
            self.assertEqual(Path(handle.resolved_path), (root / "WeVisOne-VL-2B").resolve())

    def test_handle_raises_when_download_disabled(self):
        from unittest import mock

        from wevisone_comfy.runtime import ModelHandle

        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(config, "model_roots", return_value=[Path(tmp)]):
                with self.assertRaises(RuntimeError):
                    ModelHandle(model_name="WeVisOne-VL-2B", auto_download=False)


class DownloadTests(unittest.TestCase):
    def test_download_uses_repo_and_endpoint(self):
        from unittest import mock

        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "WeVisOne-VL-2B"

            def fake_snapshot(**kwargs):
                make_model_dir(target.parent, target.name, 2048)
                return str(target)

            with mock.patch(
                "huggingface_hub.snapshot_download", side_effect=fake_snapshot
            ) as downloader, mock.patch.object(
                config, "hf_endpoint", return_value="https://hf-mirror.com"
            ):
                output = config.download_model("WeVisOne-VL-2B", target)

            kwargs = downloader.call_args.kwargs
            self.assertEqual(kwargs["repo_id"], "tencent/WeVisOne-VL-2B")
            self.assertEqual(kwargs["endpoint"], "https://hf-mirror.com")
            self.assertEqual(Path(output), target)
            self.assertTrue(config.is_model_dir(target))

    def test_download_rejects_wrong_model(self):
        from unittest import mock

        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "WeVisOne-VL-2B"

            def fake_snapshot(**kwargs):
                # 4B weights inside the 2B folder -> must be rejected
                make_model_dir(target.parent, target.name, 2560)
                return str(target)

            with mock.patch(
                "huggingface_hub.snapshot_download", side_effect=fake_snapshot
            ), mock.patch.object(config, "hf_endpoint", return_value=""):
                with self.assertRaises(RuntimeError):
                    config.download_model("WeVisOne-VL-2B", target)
