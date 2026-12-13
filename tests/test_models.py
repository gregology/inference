"""Offline tests for the models step's download check and links."""

import tempfile
import unittest
from pathlib import Path
from unittest import mock


class TestModelFiles(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def _model(self, dir, **kwargs):
        from installer.config import Model
        model = Model(id=dir, repo="org/repo", dir=dir, **kwargs)
        model_dir = self.root / dir
        model_dir.mkdir(exist_ok=True)
        # local_dir is a property on the class; give this instance its own
        patcher = mock.patch.object(type(model), "local_dir", new_callable=mock.PropertyMock,
                                    return_value=str(model_dir))
        return model, patcher

    def _touch(self, *parts):
        path = self.root.joinpath(*parts)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()

    def test_downloaded_needs_every_listed_file(self):
        from installer.steps.models import is_downloaded
        model, patcher = self._model("a", file=["m-00001-of-00002.gguf", "ngram/t.gguf"])
        with patcher:
            self._touch("a", "m-00001-of-00002.gguf")
            self.assertFalse(is_downloaded(model))
            self._touch("a", "ngram", "t.gguf")
            self.assertTrue(is_downloaded(model))

    def test_links_created_fixed_and_idempotent(self):
        from installer.steps.models import links_ok, make_links
        self._touch("base", "ngram", "t.gguf")
        self._touch("base", "ngram", "old.gguf")
        model, patcher = self._model("b", file="m-00001-of-00002.gguf",
                                     links={"m-00002-of-00002.gguf": "../base/ngram/t.gguf"})
        with patcher:
            link = self.root / "b" / "m-00002-of-00002.gguf"
            link.symlink_to("../base/ngram/old.gguf")
            self.assertFalse(links_ok(model))
            self.assertEqual(make_links(model), ["m-00002-of-00002.gguf"])
            self.assertTrue(links_ok(model))
            self.assertEqual(link.resolve(), (self.root / "base/ngram/t.gguf").resolve())
            self.assertEqual(make_links(model), [])

    def test_link_to_missing_target_fails(self):
        from installer.steps.models import make_links
        model, patcher = self._model("c", links={"s2.gguf": "../nowhere/t.gguf"})
        with patcher, self.assertRaises(RuntimeError):
            make_links(model)

    def test_real_file_is_not_replaced(self):
        from installer.steps.models import make_links
        self._touch("base", "t.gguf")
        self._touch("d", "s2.gguf")
        model, patcher = self._model("d", links={"s2.gguf": "../base/t.gguf"})
        with patcher, self.assertRaises(RuntimeError):
            make_links(model)
        self.assertFalse((self.root / "d" / "s2.gguf").is_symlink())


if __name__ == "__main__":
    unittest.main()
